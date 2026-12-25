// Full Output Contract flow driven from Java (the vogon): S1 capture -> S2 canonicalize -> S4 dispatch.
public class WeldFullFlow {
    static { System.load("/opt/tetnic-vllm/csrc/output_contract/liboc_jni_full.so"); }
    static native long contextCreate();
    static native void contextDestroy(long ctx);
    static native long capture(long ctx, String reqId, int[] tokens, int[] logprobs, byte[] reasoning,
                       long[] gpu, long[] host, byte[] hashes, long hlen, byte[] modelClass);
    static native byte[] canonicalize(long ctx, int[] tokens, byte[] meta);
    static native int dispatchSigned(long ctx, byte[] bytes);
    static native int dispatchKv(long ctx, byte[] envelope, String peer);
    static native long recordCount(long ctx);
    static native long signedQueueCount(long ctx);
    static native long kvQueueCount(long ctx, String peer);

    static final String REF =
        "4f43533101000200080000000000000065000000ca0000002f01000094010000f9ffffff00000000ffffff7f0000008006000000000000006d65746100ff";
    static String hex(byte[] b) { StringBuilder s = new StringBuilder(); for (byte x : b) s.append(String.format("%02x", x)); return s.toString(); }

    public static void main(String[] a) {
        long ctx = contextCreate();
        if (ctx == 0) { System.out.println("FAIL: context create"); System.exit(1); }

        int[] tokens = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
        int[] logprobs = {10, 20, 30};
        byte[] reasoning = {'t','h','i','n','k'};
        long[] gpu = {1000, 1001};
        long[] host = {5000};
        byte[] hashes = {(byte)0xaa,(byte)0xbb,(byte)0xcc,(byte)0xdd,(byte)0xee,(byte)0xff};
        byte[] modelClass = {'m','o','d','e','l','X'};

        // S1: capture
        long h = capture(ctx, "req-1", tokens, logprobs, reasoning, gpu, host, hashes, 3, modelClass);
        if (h < 0 || recordCount(ctx) != 1) { System.out.println("FAIL: capture"); System.exit(1); }
        System.out.println("S1 capture: handle=" + h + " records=" + recordCount(ctx));

        // S2: canonicalize (byte-identity vs the shared oracle)
        byte[] meta = {'m','e','t','a',0,(byte)0xFF};
        byte[] cb = canonicalize(ctx, tokens, meta);
        if (!hex(cb).equals(REF)) { System.out.println("FAIL: canonicalize != oracle\n  got=" + hex(cb)); System.exit(1); }
        System.out.println("S2 canonicalize: byte-identical to oracle");

        // S4: dispatch signed + kv
        if (dispatchSigned(ctx, cb) != 0 || signedQueueCount(ctx) != 1) { System.out.println("FAIL: dispatch signed"); System.exit(1); }
        byte[] envelope = {'O','C','T','P',1,2,3};
        if (dispatchKv(ctx, envelope, "peer-A") != 0 || kvQueueCount(ctx, "peer-A") != 1) { System.out.println("FAIL: dispatch kv"); System.exit(1); }
        System.out.println("S4 dispatch: signed=1 queued, kv(peer-A)=1 queued");

        contextDestroy(ctx);
        System.out.println("PASS: full S1->S2->S4 flow driven from Java (vogon)");
    }
}
