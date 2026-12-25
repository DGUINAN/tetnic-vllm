#!/usr/bin/env bash
# Output Contract build — codifies the membrane pattern for all future bindings.
# Builds: C ABI .so + GraalPy native C-API extension + JNI lib, then runs the
# full correctness suite (byte-identity across C++ / GraalPy-native / Java-JNI).
#
# THE PATTERN (see memory/weld-progress.md):
#   - Python->C hot path  = native C-API extension (812 ns), NEVER ctypes (27.6 us)
#   - Java->C hot path    = JNI (98 ns)
#   - C ABI is the stable owned core; bindings are swappable around it.
set -euo pipefail
cd "$(dirname "$0")"
DIR="$(pwd)"

GP="${GRAALPY_HOME:-/opt/graalpy-exp/graalpy3.13-25.4.4.1.1-linux-amd64}"
JH="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
EXT_SUFFIX="$("$GP/bin/graalpy" -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")"

echo "### Output Contract build @ $DIR"
echo "    GraalPy: $GP  (ext suffix: $EXT_SUFFIX)"
echo "    JDK:     $JH"
echo

echo "[1/11] C ABI shared lib (S1 capture + S2 canonical + S4 dispatch)"
g++ -O2 -std=c++17 -fPIC -shared capture.cpp canonical.cpp dispatch.cpp -o liboutput_contract.so

echo "[2/11] C++ byte-identity test (S2)"
g++ -O2 -std=c++17 canonical.cpp test_canonical.cpp -o test_canonical && ./test_canonical | tail -1

echo "[3/11] S1 capture_output + record store test"
g++ -O2 -std=c++17 capture.cpp canonical.cpp test_capture.cpp -o test_capture && ./test_capture

echo "[4/11] S4 dispatch + FULL flow S1->S2->S4 test"
g++ -O2 -std=c++17 capture.cpp canonical.cpp dispatch.cpp test_dispatch.cpp -o test_dispatch && ./test_dispatch

echo "[5/11] GraalPy native C-API extension (the fast Python->C membrane, full flow)"
g++ -O2 -std=c++17 -fPIC -c capture.cpp -o capture.o
g++ -O2 -std=c++17 -fPIC -c canonical.cpp -o canonical.o
g++ -O2 -std=c++17 -fPIC -c dispatch.cpp -o dispatch.o
gcc -O2 -fPIC -c -I"$GP/include/python3.13" oc_native.c -o oc_native.o
g++ -shared oc_native.o capture.o canonical.o dispatch.o -o "oc_native${EXT_SUFFIX}"

echo "[6/11] JNI lib (the fast Java->C membrane)"
g++ -O2 -std=c++17 -fPIC -shared -I"$JH/include" -I"$JH/include/linux" oc_jni.cpp canonical.cpp -o liboc_jni.so

echo "[7/11] Native-extension correctness (GraalPy -> C ABI, byte-identical)"
"$GP/bin/graalpy" -c "
import sys; sys.path.insert(0,'$DIR')
import oc_native
REF='4f43533101000200080000000000000065000000ca0000002f01000094010000f9ffffff00000000ffffff7f0000008006000000000000006d65746100ff'
b=oc_native.canonicalize([101,202,303,404,-7,0,2147483647,-2147483648], b'meta\x00\xff')
assert b.hex()==REF, b.hex()
print('  PASS native ext byte-identical')
" 2>&1 | grep -vE "experimental|Native-Extensions|WarnExperimental"

echo "[8/11] Java JNI correctness (Java -> C ABI, byte-identical)"
"$JH/bin/javac" OcJni.java
"$JH/bin/java" -cp . OcJni | grep PASS

echo "[9/11] Full-flow JNI lib (Java vogon drives S1->S2->S4)"
g++ -O2 -std=c++17 -fPIC -shared -I"$JH/include" -I"$JH/include/linux" oc_jni_full.cpp capture.cpp canonical.cpp dispatch.cpp -o liboc_jni_full.so

echo "[10/11] Full flow from Python (GraalPy native ext: capture->canonicalize->dispatch)"
"$GP/bin/graalpy" full_flow_native.py 2>&1 | grep -E "PASS"

echo "[11/11] Full flow from Java (vogon: capture->canonicalize->dispatch)"
"$JH/bin/javac" WeldFullFlow.java
"$JH/bin/java" -cp . WeldFullFlow | grep PASS

echo
echo "=== ALL MEMBRANES + FULL FLOW VERIFIED ==="
echo "    C++ == GraalPy-native == Java-JNI (byte-identical)"
echo "    S1->S2->S4 drivable from BOTH Python and Java"
