#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <windows.h>

static const char file_capsule[] = "instanttensor.Win32File";

static void close_file(PyObject *capsule) {
    CloseHandle(PyCapsule_GetPointer(capsule, file_capsule));
}

static PyObject *open_file(PyObject *module, PyObject *path) {
    wchar_t *wide = PyUnicode_AsWideCharString(path, NULL);
    if (!wide) return NULL;
    HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    DWORD error = GetLastError();
    PyMem_Free(wide);
    if (file == INVALID_HANDLE_VALUE)
        return PyErr_SetExcFromWindowsErrWithFilenameObject(PyExc_OSError, error, path);
    PyObject *capsule = PyCapsule_New(file, file_capsule, close_file);
    if (!capsule) CloseHandle(file);
    return capsule;
}

static PyObject *read_at(PyObject *module, PyObject *args) {
    PyObject *capsule;
    long long offset;
    Py_ssize_t size, chunk_size;
    if (!PyArg_ParseTuple(args, "OLnn:read_at", &capsule, &offset, &size, &chunk_size))
        return NULL;
    HANDLE file = PyCapsule_GetPointer(capsule, file_capsule);
    if (!file) return NULL;
    LARGE_INTEGER length;
    if (!GetFileSizeEx(file, &length)) return PyErr_SetFromWindowsErr(0);
    if (offset < 0 || size < 0 || offset > length.QuadPart || size > length.QuadPart - offset) {
        PyErr_SetString(PyExc_ValueError, "Tensor range is outside the file");
        return NULL;
    }
    if (chunk_size <= 0 || chunk_size > MAXDWORD) {
        PyErr_SetString(PyExc_ValueError, "chunk_size must fit a positive DWORD");
        return NULL;
    }

    PyObject *bytes = PyByteArray_FromStringAndSize(NULL, size);
    if (!bytes) return NULL;
    char *dst = PyByteArray_AS_STRING(bytes);
    DWORD error = ERROR_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    while (size > 0) {
        OVERLAPPED at = {0};
        at.Offset = (DWORD)offset;
        at.OffsetHigh = (DWORD)((unsigned long long)offset >> 32);
        DWORD count;
        if (!ReadFile(file, dst, (DWORD)min(size, chunk_size), &count, &at)) {
            error = GetLastError();
            break;
        }
        if (!count) {
            error = ERROR_HANDLE_EOF;
            break;
        }
        dst += count;
        offset += count;
        size -= count;
    }
    Py_END_ALLOW_THREADS
    if (error) {
        Py_DECREF(bytes);
        return PyErr_SetFromWindowsErr(error);
    }
    return bytes;
}

static PyMethodDef methods[] = {
    {"open_file", open_file, METH_O, "Open a Windows file for buffered reads."},
    {"read_at", read_at, METH_VARARGS, "Read an exact byte range at a 64-bit offset."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_C", NULL, -1, methods};

PyMODINIT_FUNC PyInit__C(void) {
    return PyModule_Create(&module);
}
