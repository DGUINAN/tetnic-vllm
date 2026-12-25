// Weld proof #2: the vogon's half — Java reaches the owned C ABI via JNI and
// reproduces the SAME canonical bytes as C++ and GraalPy. Plain OpenJDK 21, no GraalVM.
public class OcJni {
    static { System.load("/opt/tetnic-vllm/csrc/output_contract/liboc_jni.so"); }

    public native byte[] canonicalize(int[] tokenIds, byte[] meta);

    // The canonical bytes for this vector, identical across C++ / GraalPy / Java.
    static final String EXPECTED_HEX =
        "4f43533101000200080000000000000065000000ca0000002f01000094010000f9ffffff00000000ffffff7f0000008006000000000000006d65746100ff";

    static String hex(byte[] b) {
        StringBuilder s = new StringBuilder();
        for (byte x : b) s.append(String.format("%02x", x));
        return s.toString();
    }

    public static void main(String[] args) {
        int[] tokens = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
        byte[] meta = {'m', 'e', 't', 'a', 0, (byte) 0xFF};
        OcJni oc = new OcJni();

        byte[] b = oc.canonicalize(tokens, meta);
        if (b == null) { System.out.println("FAIL: null result"); System.exit(1); }
        if (b.length != 62) { System.out.println("FAIL: len " + b.length + " != 62"); System.exit(1); }
        if (b[0] != 'O' || b[1] != 'C' || b[2] != 'S' || b[3] != '1') {
            System.out.println("FAIL: magic"); System.exit(1);
        }
        // determinism
        for (int i = 0; i < 10000; i++) {
            if (!hex(oc.canonicalize(tokens, meta)).equals(hex(b))) {
                System.out.println("FAIL: drift at " + i); System.exit(1);
            }
        }
        String got = hex(b);
        if (!got.equals(EXPECTED_HEX)) {
            System.out.println("FAIL: Java bytes != C++/GraalPy ref");
            System.out.println("  java=" + got);
            System.out.println("  ref =" + EXPECTED_HEX);
            System.exit(1);
        }
        System.out.println("PASS: Java -> C ABI byte-identical to C++ and GraalPy");
        System.out.println("  java_runtime=" + System.getProperty("java.version"));
        System.out.println("  len=" + b.length + "  hex=" + got);
    }
}
