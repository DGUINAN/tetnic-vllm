// Full-flow JNI shim: the Java vogon drives the ENTIRE Output Contract —
// S1 capture -> S2 canonicalize -> S4 dispatch. The OcContext* is passed as a
// jlong (the standard JNI opaque-pointer pattern).
#include <jni.h>
#include <cstring>
#include "output_contract.h"

extern "C" {

JNIEXPORT jlong JNICALL
Java_WeldFullFlow_contextCreate(JNIEnv*, jobject) {
    return (jlong)(intptr_t)oc_context_create();
}
JNIEXPORT void JNICALL
Java_WeldFullFlow_contextDestroy(JNIEnv*, jobject, jlong ctx) {
    oc_context_destroy((OcContext*)(intptr_t)ctx);
}

JNIEXPORT jlong JNICALL
Java_WeldFullFlow_capture(JNIEnv* env, jobject, jlong ctx, jstring reqId,
                        jintArray tokens, jintArray logprobs, jbyteArray reasoning,
                        jlongArray gpu, jlongArray host, jbyteArray hashes,
                        jlong hlen, jbyteArray modelClass) {
    const char* rid = env->GetStringUTFChars(reqId, nullptr);
    jint* tok = tokens ? env->GetIntArrayElements(tokens, nullptr) : nullptr;
    jint* lp = logprobs ? env->GetIntArrayElements(logprobs, nullptr) : nullptr;
    jbyte* rs = reasoning ? env->GetByteArrayElements(reasoning, nullptr) : nullptr;
    jlong* g = gpu ? env->GetLongArrayElements(gpu, nullptr) : nullptr;
    jlong* h = host ? env->GetLongArrayElements(host, nullptr) : nullptr;
    jbyte* hs = hashes ? env->GetByteArrayElements(hashes, nullptr) : nullptr;
    jbyte* mc = modelClass ? env->GetByteArrayElements(modelClass, nullptr) : nullptr;

    int64_t handle = oc_capture_output((OcContext*)(intptr_t)ctx, rid,
        (const int32_t*)tok, tokens ? env->GetArrayLength(tokens) : 0,
        (const int32_t*)lp, logprobs ? env->GetArrayLength(logprobs) : 0,
        (const uint8_t*)rs, reasoning ? env->GetArrayLength(reasoning) : 0,
        (const int64_t*)g, gpu ? env->GetArrayLength(gpu) : 0,
        (const int64_t*)h, host ? env->GetArrayLength(host) : 0,
        (const uint8_t*)hs, hashes ? env->GetArrayLength(hashes) : 0, (int64_t)hlen,
        (const uint8_t*)mc, modelClass ? env->GetArrayLength(modelClass) : 0);

    env->ReleaseStringUTFChars(reqId, rid);
    if (tok) env->ReleaseIntArrayElements(tokens, tok, JNI_ABORT);
    if (lp) env->ReleaseIntArrayElements(logprobs, lp, JNI_ABORT);
    if (rs) env->ReleaseByteArrayElements(reasoning, rs, JNI_ABORT);
    if (g) env->ReleaseLongArrayElements(gpu, g, JNI_ABORT);
    if (h) env->ReleaseLongArrayElements(host, h, JNI_ABORT);
    if (hs) env->ReleaseByteArrayElements(hashes, hs, JNI_ABORT);
    if (mc) env->ReleaseByteArrayElements(modelClass, mc, JNI_ABORT);
    return (jlong)handle;
}

JNIEXPORT jbyteArray JNICALL
Java_WeldFullFlow_canonicalize(JNIEnv* env, jobject, jlong ctx, jintArray tokens, jbyteArray meta) {
    jint* tok = tokens ? env->GetIntArrayElements(tokens, nullptr) : nullptr;
    jbyte* m = meta ? env->GetByteArrayElements(meta, nullptr) : nullptr;
    uint8_t* out = nullptr; size_t outlen = 0;
    int32_t rc = oc_canonicalize_decision((OcContext*)(intptr_t)ctx,
        (const int32_t*)tok, tokens ? env->GetArrayLength(tokens) : 0,
        (const uint8_t*)m, meta ? env->GetArrayLength(meta) : 0, &out, &outlen);
    jbyteArray result = nullptr;
    if (rc == OC_OK) {
        result = env->NewByteArray((jsize)outlen);
        if (result) env->SetByteArrayRegion(result, 0, (jsize)outlen, (const jbyte*)out);
        oc_free(out);
    }
    if (tok) env->ReleaseIntArrayElements(tokens, tok, JNI_ABORT);
    if (m) env->ReleaseByteArrayElements(meta, m, JNI_ABORT);
    return result;
}

JNIEXPORT jint JNICALL
Java_WeldFullFlow_dispatchSigned(JNIEnv* env, jobject, jlong ctx, jbyteArray bytes) {
    jbyte* b = bytes ? env->GetByteArrayElements(bytes, nullptr) : nullptr;
    jint rc = oc_dispatch_signed((OcContext*)(intptr_t)ctx, (const uint8_t*)b,
                                bytes ? env->GetArrayLength(bytes) : 0);
    if (b) env->ReleaseByteArrayElements(bytes, b, JNI_ABORT);
    return rc;
}
JNIEXPORT jint JNICALL
Java_WeldFullFlow_dispatchKv(JNIEnv* env, jobject, jlong ctx, jbyteArray env_, jstring peer) {
    jbyte* b = env_ ? env->GetByteArrayElements(env_, nullptr) : nullptr;
    const char* p = peer ? env->GetStringUTFChars(peer, nullptr) : nullptr;
    jint rc = oc_dispatch_kv((OcContext*)(intptr_t)ctx, (const uint8_t*)b,
                            env_ ? env->GetArrayLength(env_) : 0, p);
    if (b) env->ReleaseByteArrayElements(env_, b, JNI_ABORT);
    if (p) env->ReleaseStringUTFChars(peer, p);
    return rc;
}

JNIEXPORT jlong JNICALL
Java_WeldFullFlow_recordCount(JNIEnv*, jobject, jlong ctx) {
    return (jlong)oc_record_count((OcContext*)(intptr_t)ctx);
}
JNIEXPORT jlong JNICALL
Java_WeldFullFlow_signedQueueCount(JNIEnv*, jobject, jlong ctx) {
    return (jlong)oc_signed_queue_count((OcContext*)(intptr_t)ctx);
}
JNIEXPORT jlong JNICALL
Java_WeldFullFlow_kvQueueCount(JNIEnv* env, jobject, jlong ctx, jstring peer) {
    const char* p = peer ? env->GetStringUTFChars(peer, nullptr) : nullptr;
    jlong n = (jlong)oc_kv_queue_count((OcContext*)(intptr_t)ctx, p);
    if (p) env->ReleaseStringUTFChars(peer, p);
    return n;
}

} /* extern "C" */
