// GraalPy native C-API extension — the fast Python->C membrane, now driving the
// FULL Output Contract flow: S1 capture -> S2 canonicalize -> S4 dispatch.
// The OcContext is owned by a PyCapsule (destructor frees it) — the correct
// pattern for handing a C resource to Python without leaks.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>
#include "output_contract.h"

/* ---- capsule lifecycle ---- */
static void capsule_destroy(PyObject* cap) {
    OcContext* ctx = (OcContext*)PyCapsule_GetPointer(cap, "OcContext");
    if (ctx) oc_context_destroy(ctx);
}

static PyObject* context_new(PyObject* self, PyObject* noargs) {
    OcContext* ctx = oc_context_create();
    if (!ctx) return PyErr_NoMemory();
    return PyCapsule_New(ctx, "OcContext", capsule_destroy);
}

/* ---- helpers: Python list -> C int arrays ---- */
static int list_to_int32(PyObject* list, int32_t** out, size_t* n) {
    if (list == Py_None || list == NULL) { *out = NULL; *n = 0; return 0; }
    Py_ssize_t len = PyList_Size(list);
    if (len < 0) return -1;
    int32_t* arr = (int32_t*)malloc((len > 0 ? len : 1) * sizeof(int32_t));
    if (!arr) return -1;
    for (Py_ssize_t i = 0; i < len; ++i)
        arr[i] = (int32_t)PyLong_AsLong(PyList_GET_ITEM(list, i));
    *out = arr; *n = (size_t)len; return 0;
}
static int list_to_int64(PyObject* list, int64_t** out, size_t* n) {
    if (list == Py_None || list == NULL) { *out = NULL; *n = 0; return 0; }
    Py_ssize_t len = PyList_Size(list);
    if (len < 0) return -1;
    int64_t* arr = (int64_t*)malloc((len > 0 ? len : 1) * sizeof(int64_t));
    if (!arr) return -1;
    for (Py_ssize_t i = 0; i < len; ++i)
        arr[i] = (int64_t)PyLong_AsLongLong(PyList_GET_ITEM(list, i));
    *out = arr; *n = (size_t)len; return 0;
}
/* bytes-or-None -> (ptr,len); returns 0 on success */
static int bytes_get(PyObject* obj, const char** ptr, Py_ssize_t* len) {
    if (obj == Py_None || obj == NULL) { *ptr = NULL; *len = 0; return 0; }
    return PyBytes_AsStringAndSize(obj, (char**)ptr, len);
}

/* ---- S1: capture (req_id, tokens, logprobs, reasoning, gpu, host, hashes, hlen, model_class) ---- */
static PyObject* capture(PyObject* self, PyObject* args) {
    PyObject *cap, *req, *tokens, *logprobs, *reasoning, *gpu, *host, *hashes, *hlen_o, *mclass;
    if (!PyArg_UnpackTuple(args, "capture", 10, 10,
            &cap, &req, &tokens, &logprobs, &reasoning, &gpu, &host, &hashes, &hlen_o, &mclass))
        return NULL;
    OcContext* ctx = (OcContext*)PyCapsule_GetPointer(cap, "OcContext");
    if (!ctx) return NULL;
    const char* req_id = PyUnicode_AsUTF8(req);
    if (!req_id) return NULL;

    int32_t *toks=NULL, *lps=NULL; size_t ntok=0, nlps=0;
    int64_t *gids=NULL, *hids=NULL; size_t ngpu=0, nhost=0;
    const char *rsn=NULL, *hsh=NULL, *mcl=NULL;
    Py_ssize_t rsn_len=0, hsh_len=0, mcl_len=0;
    if (list_to_int32(tokens, &toks, &ntok) || list_to_int32(logprobs, &lps, &nlps) ||
        list_to_int64(gpu, &gids, &ngpu) || list_to_int64(host, &hids, &nhost) ||
        bytes_get(reasoning, &rsn, &rsn_len) || bytes_get(hashes, &hsh, &hsh_len) ||
        bytes_get(mclass, &mcl, &mcl_len)) {
        free(toks); free(lps); free(gids); free(hids);
        PyErr_SetString(PyExc_TypeError, "capture: bad argument types");
        return NULL;
    }
    int64_t hlen = PyLong_AsLongLong(hlen_o);
    int64_t h = oc_capture_output(ctx, req_id,
        toks, ntok, lps, nlps,
        (const uint8_t*)rsn, (size_t)rsn_len,
        gids, ngpu, hids, nhost,
        (const uint8_t*)hsh, (size_t)hsh_len, hlen,
        (const uint8_t*)mcl, (size_t)mcl_len);
    free(toks); free(lps); free(gids); free(hids);
    if (h < 0) { PyErr_Format(PyExc_ValueError, "oc_capture_output rc=%lld", (long long)h); return NULL; }
    return PyLong_FromLongLong(h);
}

/* ---- S2: canonicalize (ctx-less, kept for the byte-identity test) ---- */
static PyObject* oc_canonicalize(PyObject* self, PyObject* args) {
    PyObject* tokens_list;
    char* meta_buf; Py_ssize_t meta_len;
    if (!PyArg_ParseTuple(args, "Oy#", &tokens_list, &meta_buf, &meta_len)) return NULL;
    int32_t* toks=NULL; size_t n=0;
    if (list_to_int32(tokens_list, &toks, &n)) { PyErr_SetString(PyExc_TypeError, "tokens must be list[int]"); return NULL; }
    uint8_t* out=NULL; size_t outlen=0;
    int32_t rc = oc_canonicalize_decision(NULL, toks, n, (const uint8_t*)meta_buf, (size_t)meta_len, &out, &outlen);
    free(toks);
    if (rc != OC_OK) { PyErr_Format(PyExc_RuntimeError, "oc_canonicalize_decision rc=%d", rc); return NULL; }
    PyObject* result = PyBytes_FromStringAndSize((const char*)out, (Py_ssize_t)outlen);
    oc_free(out);
    return result;
}

/* ---- S4: dispatch ---- */
static PyObject* dispatch_signed(PyObject* self, PyObject* args) {
    PyObject* cap; const char* buf; Py_ssize_t len;
    if (!PyArg_ParseTuple(args, "Oy#", &cap, &buf, &len)) return NULL;
    OcContext* ctx = (OcContext*)PyCapsule_GetPointer(cap, "OcContext");
    if (!ctx) return NULL;
    int32_t rc = oc_dispatch_signed(ctx, (const uint8_t*)buf, (size_t)len);
    return PyLong_FromLong(rc);
}
static PyObject* dispatch_kv(PyObject* self, PyObject* args) {
    PyObject* cap; const char* buf; Py_ssize_t len; const char* peer;
    if (!PyArg_ParseTuple(args, "Oy#s", &cap, &buf, &len, &peer)) return NULL;
    OcContext* ctx = (OcContext*)PyCapsule_GetPointer(cap, "OcContext");
    if (!ctx) return NULL;
    int32_t rc = oc_dispatch_kv(ctx, (const uint8_t*)buf, (size_t)len, peer);
    return PyLong_FromLong(rc);
}

/* ---- verify: read captured tokens back as bytes (little-endian i32) ---- */
static PyObject* record_tokens(PyObject* self, PyObject* args) {
    PyObject* cap; long long handle;
    if (!PyArg_ParseTuple(args, "OK", &cap, &handle)) return NULL;
    OcContext* ctx = (OcContext*)PyCapsule_GetPointer(cap, "OcContext");
    if (!ctx) return NULL;
    const int32_t* t=NULL; size_t n=0;
    int32_t rc = oc_record_get_tokens(ctx, (int64_t)handle, &t, &n);
    if (rc != OC_OK) { PyErr_Format(PyExc_KeyError, "no record %lld", handle); return NULL; }
    return PyBytes_FromStringAndSize((const char*)t, (Py_ssize_t)(n * sizeof(int32_t)));
}
static PyObject* record_count(PyObject* self, PyObject* args) {
    PyObject* cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) return NULL;
    OcContext* ctx = (OcContext*)PyCapsule_GetPointer(cap, "OcContext");
    if (!ctx) return NULL;
    return PyLong_FromLongLong(oc_record_count(ctx));
}

static PyMethodDef oc_methods[] = {
    {"context_new", context_new, METH_NOARGS, "Create an Output Contract context (capsule-owned)."},
    {"capture", capture, METH_VARARGS, "S1: capture output + KV handles."},
    {"canonicalize", oc_canonicalize, METH_VARARGS, "S2: canonicalize a decision."},
    {"dispatch_signed", dispatch_signed, METH_VARARGS, "S4: dispatch canonical bytes to consensus."},
    {"dispatch_kv", dispatch_kv, METH_VARARGS, "S4: dispatch KV envelope to a peer."},
    {"record_tokens", record_tokens, METH_VARARGS, "Read captured tokens back (LE i32 bytes)."},
    {"record_count", record_count, METH_VARARGS, "Number of captured records."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef oc_module = {
    PyModuleDef_HEAD_INIT, "oc_native", "Output Contract native membrane (full flow).", -1, oc_methods
};
PyMODINIT_FUNC PyInit_oc_native(void) { return PyModule_Create(&oc_module); }
