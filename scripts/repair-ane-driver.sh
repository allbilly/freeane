#!/bin/bash
# Manual T8103 installation only. No unload, device access, submit or reboot.
set -euo pipefail
cd "$(dirname "$0")/.."
k=$(uname -r)
[[ $k == 7.3.8+ && $EUID != 0 ]] || { echo 'Run as the regular user on 7.3.8+' >&2; exit 1; }
src="$HOME/ane_driver"
build="$PWD/.ci/ane-driver"
dir="/lib/modules/$k/extra"
image="/boot/initramfs-$k.img"
git -C "$src" merge-base --is-ancestor 8213e57 HEAD
case ${1:-} in
  --build)
    mkdir -p .ci
    tmp=$(mktemp -d .ci/ane-build.XXXXXXXX)
    git -C "$src" ls-files -z | tar -C "$src" --null -T - -cf - | tar -C "$tmp" -xf -
    make -C "$tmp" test
    make -C "$tmp" -j"$(nproc)"
    if [[ -e $build ]]; then mv -T "$build" "$tmp.previous"; fi
    mv -T "$tmp" "$build"
    ;;
  --check|--install) ;;
  *) echo "Usage: bash $0 --build | --check | --install"; exit 2 ;;
esac
cmp "$src/ane_dart.c" "$build/ane_dart.c"
grep -aFq 'fault drain refused at %#llx: %d stage=' "$build/ane.ko"
for name in ane ane_dt; do
  file="$build/$name.ko"
  [[ $(modinfo -F name "$file") == "$name" ]]
  [[ $(modinfo -F vermagic "$file") == "$k "* ]]
  sha256sum "$file"
  modinfo -n "$name"
done
[[ $1 == --install ]] || exit 0
[[ -d $dir/ane && -f $image && -c /dev/accel/accel0 ]]
sudo -v
if sudo fuser -v /dev/accel/accel0; then
  echo 'Close all ANE clients first.' >&2
  exit 1
fi
listing=$(sudo lsinitrd "$image")
backup=$(sudo mktemp -d /root/ane-backup.XXXXXXXX)
echo "Backup: $backup"
sudo cp -a "$dir/ane" "$backup/"
for name in ane ane_dt; do
  if [[ -f $dir/$name.ko ]]; then sudo cp -a "$dir/$name.ko" "$backup/"; fi
done
pattern='/ane(_dt)?\.ko(\.(xz|gz|zst))?$'
if grep -Eq "$pattern" <<<"$listing"; then sudo cp -a "$image" "$backup/"; fi
rollback() {
  trap - ERR
  echo "Installation failed. Restoring module files from $backup; do not reboot until verified." >&2
  sudo cp -a "$backup/ane/." "$dir/ane/"
  for name in ane ane_dt; do
    if sudo test -f "$backup/$name.ko"; then sudo cp -a "$backup/$name.ko" "$dir/"; fi
  done
  sudo depmod -a "$k"
  exit 1
}
trap rollback ERR
for name in ane ane_dt; do
  sudo install -m 644 "$build/$name.ko" "$dir/ane/$name.ko"
  cmp "$build/$name.ko" "$dir/ane/$name.ko"
  if [[ -f $dir/$name.ko ]]; then sudo mv "$dir/$name.ko" "$backup/$name.removed"; fi
done
sudo depmod -a "$k"
for name in ane ane_dt; do
  [[ $(modinfo -n "$name") == "$dir/ane/$name.ko" ]]
done
if grep -Eq "$pattern" <<<"$listing"; then
  new="$image.ane-new"
  [[ ! -e $new ]]
  sudo dracut --kver "$k" "$new"
  updated=$(sudo lsinitrd "$new")
  for name in ane ane_dt; do
    if grep -Eq "/$name\\.ko(\\.(xz|gz|zst))?$" <<<"$listing"; then
      grep -Eq "/extra/ane/$name\\.ko(\\.(xz|gz|zst))?$" <<<"$updated"
    fi
  done
  sudo mv -T "$new" "$image"
fi
trap - ERR
echo 'Installation verified on disk. Reboot into 7.3.8+, then run bash scripts/check-ane-driver.sh.'
