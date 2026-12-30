// Runs entirely in a dedicated worker. No report data is evaluated as code.
'use strict';
const decoder = new TextDecoder('utf-8', {fatal:true});
const cacheLimit = 48 * 1024 * 1024;
class TraceStore {
    constructor(file) {
        this.file=file;
        this.cache=new Map();
        this.cachedBytes=0;
        this.rows=[];
    }

    async read([offset,length,size],binary=false) {
        if(!Number.isSafeInteger(offset)||!Number.isSafeInteger(length)||offset<28||length<=0||
           offset+length>this.file.size)throw Error('Invalid trace block offset');
        if(this.cache.has(offset)) {
            const entry=this.cache.get(offset);
            this.cache.delete(offset);
            this.cache.set(offset,entry);
            return entry.value;
        }
        const stream=this.file.slice(offset,offset+length).stream().pipeThrough(new DecompressionStream('gzip'));
        const buffer=await new Response(stream).arrayBuffer();
        if(size!=null&&buffer.byteLength!==size)throw Error('Incorrect trace block length');
        const value=binary?new Float64Array(buffer):JSON.parse(decoder.decode(buffer));
        const weight=buffer.byteLength*(binary?1:4);
        if(weight<=cacheLimit) {
            while(this.cachedBytes+weight>cacheLimit) {
                const key=this.cache.keys().next().value;
                this.cachedBytes-=this.cache.get(key).weight;
                this.cache.delete(key);
            }
            this.cache.set(offset,{value,weight});
            this.cachedBytes+=weight;
        }
        return value;
    }

    async open() {
        const header=await this.file.slice(0,28).arrayBuffer();
        if(header.byteLength!==28||decoder.decode(header.slice(0,8))!=='ITTRACE\0')
            throw Error('Select an InstantTensor .ittrace file.');
        const fields=new DataView(header);
        if(fields.getUint32(8,true)!==1)throw Error('Unsupported .ittrace version.');
        const offset=Number(fields.getBigUint64(12,true)), length=Number(fields.getBigUint64(20,true));
        if(offset+length!==this.file.size)throw Error('Truncated or invalid .ittrace file.');
        const info=this.info=await this.read([offset,length]);
        this.lanes=info.lanes;
        let tensorCount=info.count;
        for(const block of info.index) {
            for(const [id,name,owner,size,stage,padded,start,stop,msn,aliases] of await this.read(block)) {
                if(aliases)tensorCount+=aliases.length;
                this.rows.push({id,name,owner,size,stage,padded,start,stop,msn:msn??Infinity,aliases});
            }
        }
        if(this.rows.length!==info.count||!info.ranks.length)throw Error('Invalid session index.');
        const {index,pages,details,lanes,...summary}=info;
        return {...summary,tensorCount,channels:Object.keys(lanes),names:this.rows.map(r=>r.name)};
    }

    async rowBlock(blocks,i) {
        let lo=0,hi=blocks.length;
        while(lo+1<hi) {
            const mid=(lo+hi)>>>1;
            if(blocks[mid][0]<=i)lo=mid;
            else hi=mid;
        }
        const [first,...block]=blocks[lo];
        return (await this.read(block))[i-first];
    }

    async page(indices) {
        const result=[];
        for(const i of indices) {
            const [events]=await this.rowBlock(this.info.pages,i);
            const {name,owner}=this.rows[i];
            result.push({name,owner,events:events.filter(([rank,op])=>this.rowChannels.has(rank+':'+op))});
        }
        return result;
    }

    async detail(i) {
        const [events]=await this.rowBlock(this.info.pages,i);
        return {...this.rows[i],...await this.rowBlock(this.info.details,i),events};
    }

    async scan(key,visit) {
        for(const block of this.lanes[key]??[]) {
            const a=await this.read(block,true);
            for(let j=0;j<a.length;j+=4)visit(a[j],a[j+1],a[j+2],a[j+3]);
        }
    }

    async select({query,owner,channels,all,compact,sort}) {
        this.rowChannels=new Set(channels);
        const n=this.rows.length;
        const starts=new Float64Array(n).fill(Infinity),stops=new Float64Array(n).fill(-Infinity);
        const durations=new Float64Array(n);
        if(!all)for(const key of channels) {
            await this.scan(key,(i,a,b)=>{
                starts[i]=Math.min(starts[i],a);
                stops[i]=Math.max(stops[i],b);
                durations[i]+=b-a;
            });
        }
        const indices=[],mask=new Uint8Array(n);
        for(let i=0;i<n;i++) {
            const row=this.rows[i];
            if(owner!==''&&row.owner!==+owner)continue;
            if(query&&!row.name.toLowerCase().includes(query)&&String(row.id)!==query&&
               !row.aliases?.some(name=>name.toLowerCase().includes(query)))continue;
            // Overview-only channels still need the search and source filters.
            mask[i]=1;
            if(all) {
                starts[i]=row.stage??row.start;
                stops[i]=row.stop;
            }
            if(!Number.isFinite(starts[i]))continue;
            if(!compact)durations[i]=stops[i]-starts[i];
            indices.push(i);
        }
        this.mask=mask;
        indices.sort((a,b)=>sort==='start'?starts[a]-starts[b]:sort==='duration'?durations[b]-durations[a]:
                     sort==='msn'?this.rows[a].msn-this.rows[b].msn:this.rows[a].id-this.rows[b].id);
        return {indices:Uint32Array.from(indices),starts,stops,durations};
    }

    async bandwidth(ranks,op) {
        const rates=new Map();
        for(const rank of ranks) {
            await this.scan(rank+':'+op+'-bw',(i,window,_,value)=>{
                if(this.mask[i])rates.set(window,(rates.get(window)??0)+value);
            });
        }
        const points=[];
        let peakBandwidth=0;
        for(const i of [...rates.keys()].sort((a,b)=>a-b)) {
            const rate=rates.get(i);
            peakBandwidth=Math.max(peakBandwidth,rate);
            points.push(i*this.info.bandwidthWindowMs,rate,0,0);
            if(!rates.has(i+1))points.push((i+1)*this.info.bandwidthWindowMs,0,0,0);
        }
        return {bandwidth:rates,peakBandwidth,ratePoints:Float64Array.from(points)};
    }

    async lane({rank,op,totalRanks}) {
        if(totalRanks)return this.bandwidth(totalRanks,op);
        const key=rank+':'+(op||'device');
        const cfg=this.info.ranks[rank];
        const alignment=op==='stage'?cfg?.page_size:cfg?.tensor_alignment;
        const memory=op==='stage'||op==='device';
        const blocks=this.lanes[key]??[];
        const capacity=blocks.reduce((sum,b)=>sum+b[2]/32,0);
        // Control lanes can have millions of markers. They have only one
        // timestamp, and the message kind and direction fit in a signed byte.
        if(op==='control') {
            const times=new Float64Array(capacity);
            const ids=new Uint32Array(capacity);
            const codes=new Int8Array(capacity);
            let count=0;
            await this.scan(key,(i,a,_,code)=>{
                if(!this.mask[i])return;
                times[count]=a;
                ids[count]=i;
                codes[count++]=code;
            });
            return {times,ids,codes,count,peak:0,covered:0};
        }
        const events=new Float64Array(op?capacity*4:0);
        const changes=[],remote=[];
        let count=0;
        const registration=op==='host_register'||op==='window_register';
        await this.scan(key,(i,a,b,extra)=>{
            // Registration records use the buffer offset in place of a tensor index.
            if(!registration&&!this.mask[i])return;
            const row=this.rows[i];
            if(!op) {
                if(row.owner===rank)addInterval(changes,row.stage,b);
                else addInterval(remote,a,b);
                return;
            }
            events[count++]=i;
            events[count++]=a;
            events[count++]=b;
            events[count++]=extra;
            if(memory) {
                const bytes=op==='stage'?row.padded:row.size;
                const allocated=alignment?Math.max(1,Math.ceil(bytes/alignment))*alignment:0;
                addInterval(changes,a,b,row.size,allocated);
            } else if(op!=='io')addInterval(changes,a,b);
        });
        if(!op)return {local:stats(changes,true),remote:stats(remote,true)};
        if(op==='io')await this.scan(rank+':chunks',(i,a,b)=>{
            if(this.mask[i])addInterval(changes,a,b);
        });
        const result=stats(changes,memory||op==='io');
        result.hasAllocation=!!alignment;
        result.events=events.subarray(0,count);
        result.count=count/4;
        if(this.lanes[key+'-bw'])Object.assign(result,await this.bandwidth([rank],op));
        return result;
    }
}

function addInterval(changes,a,b,size=0,reserved=0) {
    if(b>a)changes.push([a,1,size,reserved],[b,-1,-size,-reserved]);
}
function stats(changes,keep) {
    changes.sort((a,b)=>a[0]-b[0]);
    const points=new Float64Array(keep?4*changes.length:0);
    let used=0,count=0,payload=0,allocated=0,peak=0,peakPayload=0,peakAllocated=0,covered=0,last=0;
    for(let i=0;i<changes.length;) {
        const time=changes[i][0];
        if(count)covered+=time-last;
        while(i<changes.length&&changes[i][0]===time) {
            const [,delta,size,reserved]=changes[i++];
            count+=delta;
            payload+=size;
            allocated+=reserved;
        }
        last=time;
        peak=Math.max(peak,count);
        peakPayload=Math.max(peakPayload,payload);
        peakAllocated=Math.max(peakAllocated,allocated);
        if(keep) {
            points[used++]=time;
            points[used++]=count;
            points[used++]=payload;
            points[used++]=allocated;
        }
    }
    return {covered,peak,peakPayload,peakAllocated,points:used<points.length/2?points.slice(0,used):points.subarray(0,used)};
}

let store,queue=Promise.resolve(),revision=0;
onmessage=({data:{id,method,args,version}})=>{
    if(method==='select')revision=version;
    queue=queue.then(async()=>{
        try {
            if(method==='open')store=new TraceStore(args);
            if(version<revision&&method!=='detail')return postMessage({id});
            const value=await store[method](args);
            const transfer=[];
            for(const item of [value,...Object.values(value)]) {
                if(ArrayBuffer.isView(item))transfer.push(item.buffer);
                else if(item?.points instanceof Float64Array)transfer.push(item.points.buffer);
            }
            postMessage({id,value},[...new Set(transfer)]);
        } catch(error) {
            postMessage({id,error:error.message});
        }
    });
};
