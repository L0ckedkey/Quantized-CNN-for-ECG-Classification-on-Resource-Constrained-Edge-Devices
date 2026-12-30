#!/bin/bash
cd "$(dirname "$0")"
mkdir -p results
[ -f /root/el_ecg_clocks_backup.conf ] || jetson_clocks --store /root/el_ecg_clocks_backup.conf
jetson_clocks
jetson_clocks --show > results/clocks.txt
nvpmodel -q > results/nvpmodel.txt
cat /etc/nv_tegra_release > results/system.txt
~/el_trt/bin/python -c "import tensorrt;print('tensorrt',tensorrt.__version__)" >> results/system.txt
~/jp6/bin/python -c "import torch;print('torch',torch.__version__)" >> results/system.txt
echo "== train"; date
~/jp6/bin/python train_jetson.py || exit 1
echo "== trt"; date
~/el_trt/bin/python trt_jetson.py || exit 1
echo "== bench trtexec"; date
~/el_trt/bin/python bench_jetson.py || exit 1
echo "== bench pytorch"; date
~/jp6/bin/python bench_torch.py || exit 1
jetson_clocks --restore /root/el_ecg_clocks_backup.conf
date; echo ALLDONE
