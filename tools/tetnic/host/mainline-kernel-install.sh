#!/bin/bash
# Install an Ubuntu mainline kernel (kernel.ubuntu.com/mainline debs) so DKMS (nvidia) builds for it.
#
# Why: mainline -generic headers debs now Depend on libssl4, which this Ubuntu (resolute) lacks ->
# apt refuses the headers -> DKMS cannot build nvidia -> reboot into a kernel with no GPU driver.
# Fix: repack the -generic headers deb without libssl4 and with scripts/sign-file rebuilt against
# the installed OpenSSL 3, then install headers BEFORE the image so the dkms postinst hook finds them.
# Refuses to report success unless nvidia.ko exists for the new kernel (when nvidia-dkms is installed).
#
# usage: mainline-kernel-install.sh DIR    (DIR holds linux-{headers,modules,image-unsigned}-*.deb)
# 2026-10-30 Claude (xeon-ai-1/2 7.3.1 driver fix). Rollback: dpkg -r the 4 packages for that version.
set -euo pipefail
DIR=$(realpath "${1:?usage: $0 DIR}")
HALL=$(ls "$DIR"/linux-headers-*_all.deb)
HGEN=$(ls "$DIR"/linux-headers-*-generic_*_amd64.deb)
MODS=$(ls "$DIR"/linux-modules-*-generic_*_amd64.deb)
IMG=$(ls "$DIR"/linux-image-*-generic_*_amd64.deb)
KVER=$(dpkg-deb -f "$MODS" Package | sed 's/^linux-modules-//')
echo "kernel $KVER"

WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
dpkg-deb -R "$HGEN" "$WORK/h"
# drop libssl4 / libcrypto4-style deps that resolute cannot satisfy (keep everything else)
sed -i -E '/^Depends:/{s/, *libssl[0-9]+[^,]*//g;s/libssl[0-9]+[^,]*, *//g}' "$WORK/h/DEBIAN/control"
grep '^Depends:' "$WORK/h/DEBIAN/control"
SF=$(ls -d "$WORK"/h/usr/src/linux-headers-*-generic)/scripts
if [ -f "$SF/sign-file.c" ] || [ -f "$(ls -d /usr/src/linux-headers-${KVER%-generic}/scripts 2>/dev/null)/sign-file.c" ]; then
  SRC=$SF/sign-file.c; [ -f "$SRC" ] || SRC=/usr/src/linux-headers-${KVER%-generic}/scripts/sign-file.c
  [ -f "$SRC" ] || SRC=$(dpkg-deb --fsys-tarfile "$HALL" | tar -x -O --wildcards '*/scripts/sign-file.c' > "$WORK/sign-file.c" && echo "$WORK/sign-file.c")
  # same flags as scripts/Makefile (HOSTCFLAGS_sign-file.o); uapi headers come from the _all headers tree
  HALLDIR=/usr/src/$(dpkg-deb -f "$HALL" Package)
  [ -d "$HALLDIR/include/uapi" ] || { dpkg-deb -x "$HALL" "$WORK/all"; HALLDIR=$(ls -d "$WORK"/all/usr/src/linux-headers-*); }
  gcc -O2 -o "$SF/sign-file" "$SRC" -I"$HALLDIR/tools/include/uapi" -I"$HALLDIR/include/uapi" -lcrypto -Wno-deprecated-declarations
  ldd "$SF/sign-file" | grep -q "not found" && { echo "sign-file still has missing libs"; exit 1; }
fi
dpkg-deb --root-owner-group -b "$WORK/h" "$WORK/headers-generic-repacked.deb" >/dev/null

# headers first, then modules, then image (image postinst runs dkms autoinstall)
sudo dpkg -i "$HALL" "$WORK/headers-generic-repacked.deb"
sudo dpkg -i "$MODS" "$IMG"
sudo dkms autoinstall -k "$KVER" || true
dkms status -k "$KVER" || true

if dpkg -s nvidia-dkms-580 >/dev/null 2>&1 || ls /usr/src/nvidia-* >/dev/null 2>&1; then
  if modinfo -k "$KVER" nvidia >/dev/null 2>&1; then
    echo "OK: nvidia module present for $KVER -> safe to reboot"
  else
    echo "FAIL: no nvidia module for $KVER -> DO NOT REBOOT into it"; exit 2
  fi
else
  echo "OK: $KVER installed (no nvidia-dkms on this host)"
fi
