// Only the scrolled viewport has a backing bitmap. Lane data is released
// when it leaves the viewport, independently of the worker's block cache.
let overviewTracks=[],paintFrame;
const windowMs=data.bandwidthWindowMs;
const isMemory=op=>op==='stage'||op==='device';
const hasUsage=op=>isMemory(op)||op==='io';
const allOps=()=>selectedOps.size===operationOptions.size;
function ioDepth(rank,count) {
    const limit=data.ranks[rank].io_depth;
    return limit==null?String(count):count+' / '+limit;
}
function usageAt(track,time) {
    const a=track.points;
    let lo=0,hi=a.length/4;
    while(lo<hi) {
        const mid=(lo+hi)>>>1;
        if(a[4*mid]<=time)lo=mid+1;
        else hi=mid;
    }
    const j=4*(lo-1);
    return {count:a[j+1]??0,payload:a[j+2]??0,allocated:a[j+3]??0};
}
function buildOverview() {
    const tracks=[];
    const scales=new Map();
    if(allOps())for(const rank of ranks)if(selectedRanks.has(rank))tracks.push({rank});
    for(const op of operationOptions.keys())if(selectedOps.has(op))for(const rank of laneOrder) {
        if(!selectedRanks.has(rank)||(managers[rank]&&op!=='control'))continue;
        tracks.push({rank,op,hasAllocation:!!data.ranks[rank]?.[op==='stage'?'page_size':'tensor_alignment']});
    }
    let height=tracks.length&&!tracks[0].op?28:0;
    for(const track of tracks) {
        track.top=height;
        const {op,rank}=track;
        if(!scales.has(op))scales.set(op,{count:1,bytes:1,rate:0});
        track.scale=scales.get(op);
        height+=isMemory(op)?104:op==='io'?64:op?48:43;
        track.barBottom=height;
        track.hasRate=channels.has(rank+':'+op+'-bw');
        if(track.hasRate)height+=40;
        track.bottom=height;
    }
    overviewTracks=tracks;
    $('overview').style.height=Math.max(43,height)+'px';
    overviewLabel();
}
function schedulePaint() {
    if(!paintFrame)paintFrame=requestAnimationFrame(drawOverview);
}
function drawOverview() {
    paintFrame=0;
    const el=$('overview'),scroller=$('overviewScroll'),canvas=$('plot');
    const width=el.clientWidth,height=scroller.clientHeight,scroll=scroller.scrollTop;
    const ratio=window.devicePixelRatio||1;
    if(!width||!height)return;
    canvas.style.height=height+'px';
    if(canvas.width!==Math.round(width*ratio))canvas.width=Math.round(width*ratio);
    if(canvas.height!==Math.round(height*ratio))canvas.height=Math.round(height*ratio);
    const ctx=canvas.getContext('2d');
    ctx.setTransform(ratio,0,0,ratio,0,-scroll*ratio);
    ctx.clearRect(0,scroll,width,height+1);
    ctx.font='11px system-ui';
    const label=(x,y,text)=>{ctx.fillStyle='#50697d';ctx.fillText(text,x,y)};
    function divider(x,y) {
        ctx.fillStyle='#dde6ed';
        ctx.fillRect(x,y,width-x,1);
    }
    if(overviewTracks.length&&!overviewTracks[0].op) {
        label(12,18,'Resident tensors');
        for(const [x,color,text] of [[4,kinds.io[1],'Local'],[66,kinds.send[1],'Remote']]) {
            ctx.fillStyle=color;
            ctx.fillRect(labelWidth+x,10,8,8);
            label(labelWidth+x+13,18,text);
        }
    }
    const pixels=Math.max(1,Math.floor(width-labelWidth));
    const x=t=>(t-lo)*pixels/(hi-lo);
    function steps(points,column,bottom,peak,color) {
        if(!peak)return;
        ctx.beginPath();
        let prev=0;
        ctx.moveTo(labelWidth,bottom);
        for(let i=0;i<points.length;i+=4) {
            const time=points[i],value=points[i+column];
            if(time>hi)break;
            if(time>=lo) {
                const left=labelWidth+x(time);
                ctx.lineTo(left,bottom-32*prev/peak);
                ctx.lineTo(left,bottom-32*value/peak);
            }
            prev=value;
        }
        ctx.lineTo(width,bottom-32*prev/peak);
        ctx.strokeStyle=color;ctx.lineWidth=1.4;ctx.stroke();
        ctx.lineTo(width,bottom);ctx.lineTo(labelWidth,bottom);
        ctx.fillStyle=color+'16';ctx.fill();
    }
    function bars(track) {
        const {op,barBottom,top,series}=track;
        const {events,count,times,codes}=series;
        const h=hasUsage(op)?14:30,y=hasUsage(op)?barBottom-21:top+9;
        // Store the topmost event per pixel for both drawing and hit testing.
        if(!track.hits||track.lo!==lo||track.hi!==hi||track.hits[0].length!==pixels) {
            track.lo=lo;
            track.hi=hi;
            track.hits=Array.from({length:times?2:1},()=>new Int32Array(pixels).fill(-1));
            if(times) {
                for(let i=0;i<count;i++) {
                    const pixel=Math.floor(x(times[i]));
                    if(pixel>=0&&pixel<pixels)track.hits[codes[i]<0?1:0][pixel]=i;
                }
            } else for(let i=0;i<events.length;i+=4) {
                const start=events[i+1],stop=events[i+2];
                if(stop<lo||start>hi)continue;
                const left=Math.max(0,Math.floor(x(start)));
                const right=Math.min(pixels,Math.max(left+1,Math.ceil(x(stop))));
                track.hits[0].fill(i,left,right);
            }
        }
        const hits=track.hits;
        hits.forEach((line,band)=>{
            ctx.fillStyle=kinds[op==='control'?(band?'rx':'tx'):op][1];
            for(let i=0;i<pixels;) {
                if(line[i]<0){i++;continue}
                const from=i;
                while(i<pixels&&line[i]>=0)i++;
                ctx.fillRect(labelWidth+from,y+band*h/hits.length,i-from,h/hits.length);
            }
        });
    }
    for(const track of overviewTracks) {
        if(track.bottom<scroll||track.top>scroll+height) {
            track.series=null;track.hits=null;
            continue;
        }
        const {op,top:y,rank,barBottom,series,scale}=track;
        const name=laneName(rank,labelWidth<225);
        divider(0,y);
        if(!series) {
            label(12,y+17,name+' · '+(op?channelNames.get(op):'Resident tensors'));
            if(!track.loading) {
                track.loading=true;
                request('lane',{rank,op}).then(result=>{
                    if(!result||!overviewTracks.includes(track))return;
                    track.series=result;
                    // Keep ranks comparable without reading offscreen channels.
                    scale.count=Math.max(scale.count,op?result.peak:Math.max(result.local.peak,result.remote.peak));
                    if(isMemory(op))scale.bytes=Math.max(scale.bytes,result.hasAllocation?result.peakAllocated:result.peakPayload);
                    scale.rate=Math.max(scale.rate,result.peakBandwidth??0);
                    track.loading=false;
                    if(overviewTracks.length===1)overviewLabel();
                    schedulePaint();
                });
            }
            continue;
        }
        if(!op) {
            const {local,remote}=series;
            label(12,y+16,name+'   Local '+local.peak);
            label(12,y+32,'Remote '+remote.peak);
            divider(labelWidth,y+38);
            steps(local.points,1,y+38,scale.count,kinds.io[1]);
            steps(remote.points,1,y+38,scale.count,kinds.send[1]);
            continue;
        }
        const {count,peak,covered,points,bandwidth,peakBandwidth}=series;
        label(12,y+16,managers[rank]?name:name+' · '+channelNames.get(op));
        if(hasUsage(op)) {
            label(12,y+32,op==='io'?'Peak depth '+ioDepth(rank,peak):'Peak '+peak+' tensors');
            divider(labelWidth,y+37);
            steps(points,1,y+37,scale.count,op==='device'?kinds.send[1]:kinds.io[1]);
        }
        if(isMemory(op)) {
            const max=series.hasAllocation?series.peakAllocated:series.peakPayload;
            label(12,y+56,series.hasAllocation?'Allocated bytes':'Payload bytes');
            label(12,y+72,'Peak '+bytes(max));
            divider(labelWidth,y+77);
            steps(points,series.hasAllocation?3:2,y+77,scale.bytes,kinds.h2d[1]);
        }
        label(12,barBottom-(hasUsage(op)?8:14),!count?'No events':peak?
            fmt(100*covered/maxTime,1)+'% covered':count+' markers');
        bars(track);
        if(bandwidth) {
            label(12,barBottom+12,'Bandwidth · '+windowMs+' ms');
            label(12,barBottom+28,'Peak '+fmt(peakBandwidth,2)+' GB/s');
            divider(labelWidth,track.bottom-5);
            steps(series.ratePoints,1,track.bottom-5,scale.rate,kinds[op][1]);
        }
    }
}
function hit(track,y,x) {
    if(!track?.hits||!track.series)return;
    const height=hasUsage(track.op)?14:30;
    const top=hasUsage(track.op)?track.barBottom-21:track.top+9;
    const band=Math.floor((y-top)*track.hits.length/height);
    const i=track.hits[band]?.[Math.floor(x)];
    if(!(i>=0))return;
    const {events,times,ids,codes}=track.series;
    if(times)return {index:ids[i],event:[track.rank,codes[i]<0?'rx':'tx',times[i],times[i],
        data.kinds[Math.abs(codes[i])-1]]};
    return {index:events[i],event:[track.rank,track.op,events[i+1],events[i+2],
        events[i+3]===-1?null:events[i+3]]};
}
$('overviewScroll').onscroll=schedulePaint;
