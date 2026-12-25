// Decompose the JNI per-call cost: boundary vs allocation vs full work.
public class Decompose {
    static { System.load("/opt/tetnic-vllm/csrc/output_contract/liboc_jni_decompose.so"); }
    native int boundaryOnly();
    native byte[] allocOnly(int len);
    native byte[] canonicalize(int[] tokenIds, byte[] meta);

    static double time(String label, Runnable r, long n) {
        for (long i = 0; i < 200000; i++) r.run();  // warmup
        long t0 = System.nanoTime();
        for (long i = 0; i < n; i++) r.run();
        long t1 = System.nanoTime();
        double ns = (t1 - t0) / (double) n;
        System.out.printf("%-34s %8.1f ns/call  (%.1f M/s)\n", label, ns, 1000.0 / ns);
        return ns;
    }

    public static void main(String[] a) {
        Decompose d = new Decompose();
        final long N = 5000000;
        final int[] tokens = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
        final byte[] meta = {'m', 'e', 't', 'a', 0, (byte) 0xFF};
        final long[] sink = {0};
        time("1) JNI boundary only (return const)", () -> sink[0] += d.boundaryOnly(), N);
        time("2) + NewByteArray(62) (Java alloc)", () -> sink[0] += d.allocOnly(62).length, N);
        time("3) full canonicalize (all of it)", () -> sink[0] += d.canonicalize(tokens, meta).length, N);
        System.out.println("(sink=" + sink[0] + ")");
    }
}
