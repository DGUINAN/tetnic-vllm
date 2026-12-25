// Decomposition JNI shim: isolate the boundary cost from the allocation cost.
#include <jni.h>
#include <cstring>
#include "output_contract.h"

// 1) Pure JNI boundary: cross into native, return a constant. No allocation, no copies.
extern "C" JNIEXPORT jint JNICALL
Java_Decompose_boundaryOnly(JNIEnv* /*env*/, jobject /*self*/) {
    return 42;
}

// 2) Boundary + a Java heap allocation only (NewByteArray), no native work.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_Decompose_allocOnly(JNIEnv* env, jobject /*self*/, jint len) {
    return env->NewByteArray((jsize)len);
}

// 3) Full canonicalize: boundary + input array reads + native malloc + Java byte[] + copy out.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_Decompose_canonicalize(JNIEnv* env, jobject /*self*/, jintArray tokenIds, jbyteArray meta) {
    jsize nt = tokenIds ? env->GetArrayLength(tokenIds) : 0;
    jint* toks = (nt > 0) ? env->GetIntArrayElements(tokenIds, nullptr) : nullptr;
    jsize ml = meta ? env->GetArrayLength(meta) : 0;
    jbyte* m = (ml > 0) ? env->GetByteArrayElements(meta, nullptr) : nullptr;
    uint8_t* out = nullptr; size_t outlen = 0;
    int32_t rc = oc_canonicalize_decision(nullptr, toks, (size_t)nt, (const uint8_t*)m, (size_t)ml, &out, &outlen);
    jbyteArray result = nullptr;
    if (rc == OC_OK) {
        result = env->NewByteArray((jsize)outlen);
        if (result) env->SetByteArrayRegion(result, 0, (jsize)outlen, (const jbyte*)out);
        oc_free(out);
    }
    if (toks) env->ReleaseIntArrayElements(tokenIds, toks, JNI_ABORT);
    if (m) env->ReleaseByteArrayElements(meta, m, JNI_ABORT);
    return result;
}
