#!/bin/sh
# diagnose-pci.sh - run this from an Ubuntu Live USB to find out whether the
# Tesla K80s are visible at the PCIe level at all.
#
# Why this exists: Windows cannot show a device that the BIOS/POST never
# enumerated. If the cards are not on the bus in Linux either, the problem is
# physical (slot power, riser, card, or BIOS setting), and no amount of driver
# work in Windows will help. If Linux DOES see them, the cards are fine and the
# problem is Windows-side.
#
# How to run:
#   1. Boot the Ubuntu Live USB, choose "Try Ubuntu" (do not install).
#   2. Open a terminal (Ctrl+Alt+T).
#   3. Mount the Windows data drive and run this script:
#        sudo mkdir -p /mnt/win
#        sudo mount -o ro /dev/nvme0n1p2 /mnt/win 2>/dev/null || \
#        sudo mount -o ro /dev/sda3 /mnt/win 2>/dev/null
#        ls /mnt/win                       # find the drive that has llama.cpp-master
#        sudo sh /mnt/win/llama.cpp-master/diagnose-pci.sh
#   4. The report is written next to this script as pci-report.txt on the
#      Windows drive, so you can read it after booting back into Windows.
#
# ASCII-only, POSIX sh.

OUT_DIR=$(cd "$(dirname "$0")" && pwd)
OUT="$OUT_DIR/pci-report.txt"

{
  echo "==================== Tesla K80 PCIe diagnosis ===================="
  date
  echo
  echo "---- 1. is there any NVIDIA device on the bus? (vendor 10de) ----"
  echo "     K80 device id is 102d. Expect: 10de:102d entries below."
  lspci -nn | grep -i -E '10de|nvidia' || echo "     >>> NOTHING FOUND : no NVIDIA device enumerated at all"
  echo
  echo "---- 2. full PCI tree (what sits behind which root port) ----"
  lspci -tv 2>/dev/null || lspci -t
  echo
  echo "---- 3. all PCI devices, vendor decoded ----"
  lspci -nn
  echo
  echo "---- 4. PCIe link status for every NVIDIA device present ----"
  for d in $(lspci -D -nn | grep -i '10de' | cut -d' ' -f1); do
    echo "  == $d =="
    lspci -vv -s "$d" 2>/dev/null | grep -i -E 'LnkCap|LnkSta|Kernel driver|Region|!!!' 
  done
  echo
  echo "---- 5. kernel messages about PCIe / NVIDIA ----"
  dmesg 2>/dev/null | grep -i -E 'pcie|nvidia|nouveau|nmi|link down|AER' | tail -60 \
    || sudo dmesg | grep -i -E 'pcie|nvidia|link down|AER' | tail -60
  echo
  echo "---- 6. PCIe AER (correctable/uncorrectable) errors ----"
  dmesg 2>/dev/null | grep -i -E 'aer|corrected error|uncorrected' | tail -30 || echo "     none"
  echo
  echo "---- 7. slot / bridge inventory ----"
  lspci -nn | grep -i -E 'bridge|root port' || true
  echo
  echo "---- 8. verdict helper ----"
  if lspci -nn | grep -qi '10de'; then
    echo "     NVIDIA DEVICE IS PRESENT ON THE BUS."
    echo "     -> The card is alive. The Windows failure is a driver/registry problem."
  else
    echo "     NO NVIDIA DEVICE ON THE BUS."
    echo "     -> Physical/BIOS problem: check 8-pin aux power, the riser, the slot,"
    echo "        and the BIOS Above-4G-Decoding / PCIe bifurcation settings."
  fi
  echo "==================== end ===================="
} > "$OUT" 2>&1

echo "report written to: $OUT"
echo
cat "$OUT"
