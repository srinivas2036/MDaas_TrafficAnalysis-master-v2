# Quick AWS Test Deployment Guide for the DeepStream Traffic Analytics Pipeline

This guide is for **getting the pipeline running quickly on AWS for testing**.  
It is intentionally optimized for **speed and simplicity**, not long-term production hardening.

## 1. What you are deploying

You have a 3-step workflow:

1. **`detect_and_track_production.py`**  
   Runs DeepStream detection + tracking and writes `tracking.csv`

2. **`build_nvdsanalytics_config_production.py`**  
   Reads `tracking.csv`, infers roads/lanes, and writes:
   - `nvdsanalytics_config.txt`
   - `lanes_debug.png`

3. **`full_analytics_pipeline_production.py`**  
   Runs the final DeepStream analytics pipeline and writes:
   - annotated output video
   - analytics CSV
   - lane stats CSV
   - road stats CSV
   - lane time-series CSV
   - road time-series CSV

## 2. Fastest AWS setup

For quick testing, use:

- **EC2**
- **Ubuntu 22.04**
- **NVIDIA GPU instance**
- **Direct SSH access**
- **Single machine**
- **Local EBS storage**
- Optional: copy results back with `scp` or upload manually to S3

### Recommended instance types

Start with one of these:

- `g4dn.xlarge` → cheapest reasonable starting point
- `g5.xlarge` → better headroom if available in your region

If you only want to test one or a few videos, `g4dn.xlarge` is usually enough.

## 3. What to launch in AWS Console

### EC2 settings

- **AMI**: Ubuntu Server 22.04 LTS
- **Instance type**: `g4dn.xlarge` or `g5.xlarge`
- **Storage**: 100 GB gp3
- **Security group**:
  - inbound SSH 22 from **your IP only**
- **Key pair**: create or use existing

After launch, note:
- Public IP
- SSH key path

## 4. Connect to the instance

From your local machine:

```bash
ssh -i /path/to/key.pem ubuntu@YOUR_EC2_PUBLIC_IP
```

## 5. Update the server

```bash
sudo apt update
sudo apt upgrade -y
```

## 6. Check whether NVIDIA driver is already available

Run:

```bash
nvidia-smi
```

### If it works
You are good.

### If it fails
Install the NVIDIA driver:

```bash
sudo ubuntu-drivers autoinstall
sudo reboot
```

Reconnect after reboot and run:

```bash
nvidia-smi
```

You should see the GPU.

## 7. Install basic dependencies

```bash
sudo apt update
sudo apt install -y \
    python3-pip \
    python3-venv \
    python3-opencv \
    git \
    wget \
    curl \
    unzip \
    ffmpeg
```

## 8. Install Docker

```bash
sudo apt install -y docker.io
sudo systemctl enable docker
sudo systemctl start docker
sudo usermod -aG docker ubuntu
```

Log out and reconnect:

```bash
exit
ssh -i /path/to/key.pem ubuntu@YOUR_EC2_PUBLIC_IP
```

Check:

```bash
docker --version
```

## 9. Install NVIDIA Container Toolkit

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Test GPU in Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

## 10. Pull the DeepStream container

```bash
docker pull nvcr.io/nvidia/deepstream:8.0-triton-multiarch
```

## 11. Create working directories

```bash
mkdir -p ~/traffic-analytics/{app,input,output,configs,logs}
```

Recommended layout:

```text
~/traffic-analytics/
  app/
  input/
  output/
  configs/
  logs/
```

## 12. Upload your files

Copy:

- `detect_and_track_production.py`
- `build_nvdsanalytics_config_production.py`
- `full_analytics_pipeline_production.py`
- `dstest1_pgie_config.txt`
- `tracker_config.txt`
- one or more test videos

Example:

```bash
scp -i /path/to/key.pem \
  detect_and_track_production.py \
  build_nvdsanalytics_config_production.py \
  full_analytics_pipeline_production.py \
  dstest1_pgie_config.txt \
  tracker_config.txt \
  input.mp4 \
  ubuntu@YOUR_EC2_PUBLIC_IP:~/traffic-analytics/
```

Then on the EC2 box:

```bash
cd ~/traffic-analytics
mkdir -p input output
mv input.mp4 input/
```

## 13. Start a DeepStream shell inside Docker

```bash
docker run --rm -it --gpus all \
  -v ~/traffic-analytics:/workspace \
  -w /workspace \
  nvcr.io/nvidia/deepstream:8.0-triton-multiarch \
  bash
```

Inside the container, install Python packages needed by the scripts:

```bash
pip3 install pandas numpy scikit-learn matplotlib
```

If OpenCV for Python is not available inside the container:

```bash
apt-get update
apt-get install -y python3-opencv
```

## 14. Quick sanity checks inside container

```bash
ls -lah /workspace
ls -lah /workspace/input
python3 -c "import pyds; print('pyds ok')"
nvidia-smi
```

## 15. Run the three-step workflow

### Step 1 — Detect and track

```bash
python3 detect_and_track_production.py /workspace/input/input.mp4 \
  --pgie-config /workspace/dstest1_pgie_config.txt \
  --tracker-config /workspace/tracker_config.txt \
  --output-csv /workspace/output/tracking.csv
```

If you want a tracking video too:

```bash
python3 detect_and_track_production.py /workspace/input/input.mp4 \
  --pgie-config /workspace/dstest1_pgie_config.txt \
  --tracker-config /workspace/tracker_config.txt \
  --output-csv /workspace/output/tracking.csv \
  --render-output \
  --output-video /workspace/output/tracking_output.mp4
```

### Step 2 — Build lane config

```bash
python3 build_nvdsanalytics_config_production.py \
  --csv /workspace/output/tracking.csv \
  --video /workspace/input/input.mp4 \
  --output-config /workspace/output/nvdsanalytics_config.txt \
  --output-viz /workspace/output/lanes_debug.png
```

### Step 3 — Run full analytics pipeline

```bash
python3 full_analytics_pipeline_production.py /workspace/input/input.mp4 \
  --pgie-config /workspace/dstest1_pgie_config.txt \
  --tracker-config /workspace/tracker_config.txt \
  --analytics-config /workspace/output/nvdsanalytics_config.txt \
  --output-video /workspace/output/analytics_output.mp4 \
  --output-csv /workspace/output/traffic_metrics.csv \
  --lane-stats-csv /workspace/output/lane_stats.csv \
  --road-stats-csv /workspace/output/road_stats.csv \
  --lane-timeseries-csv /workspace/output/lane_timeseries.csv \
  --road-timeseries-csv /workspace/output/road_timeseries.csv
```

For cleaner output, leave both of these off:
- `--draw-roi-overlay`
- `--render-boxes`

For debugging, enable one or both.

## 16. What files you should see after a successful test

In `~/traffic-analytics/output/`:

- `tracking.csv`
- `tracking_output.mp4` (if enabled)
- `nvdsanalytics_config.txt`
- `lanes_debug.png`
- `analytics_output.mp4`
- `traffic_metrics.csv`
- `lane_stats.csv`
- `road_stats.csv`
- `lane_timeseries.csv`
- `road_timeseries.csv`

Check:

```bash
ls -lah ~/traffic-analytics/output
```

## 17. Copy results back to your local machine

From your local machine:

```bash
scp -i /path/to/key.pem -r \
  ubuntu@YOUR_EC2_PUBLIC_IP:~/traffic-analytics/output \
  ./aws-test-output
```

## 18. Common quick-test problems and fixes

### Problem: `nvidia-smi` works on host but not in container
Make sure you started Docker with GPU access:

```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

### Problem: model/config paths fail inside container
Always use absolute container paths such as:

```bash
/workspace/dstest1_pgie_config.txt
/workspace/tracker_config.txt
/workspace/output/nvdsanalytics_config.txt
```

### Problem: lane generation looks wrong
Verify `tracking.csv` has enough tracks, inspect `lanes_debug.png`, and adjust:
- `--min-track-len`
- `--min-displacement`
- lane reversal settings inside the builder script
- `--lanes-per-road`

### Problem: output video too cluttered
Do not use:
- `--draw-roi-overlay`
- `--render-boxes`

Unless you are debugging.

### Problem: `display_meta.line_params` index error
Use the latest `full_analytics_pipeline_production.py`, which bounds the number of drawn lines to the actual available array length.

## 19. Fastest repeatable workflow for testing multiple videos

Once your EC2 setup is working:

```bash
cd ~/traffic-analytics

docker run --rm -it --gpus all \
  -v ~/traffic-analytics:/workspace \
  -w /workspace \
  nvcr.io/nvidia/deepstream:8.0-triton-multiarch \
  bash
```

Then inside the container:

```bash
pip3 install pandas numpy scikit-learn matplotlib

python3 detect_and_track_production.py /workspace/input/video1.mp4 \
  --pgie-config /workspace/dstest1_pgie_config.txt \
  --tracker-config /workspace/tracker_config.txt \
  --output-csv /workspace/output/video1_tracking.csv

python3 build_nvdsanalytics_config_production.py \
  --csv /workspace/output/video1_tracking.csv \
  --video /workspace/input/video1.mp4 \
  --output-config /workspace/output/video1_nvdsanalytics_config.txt \
  --output-viz /workspace/output/video1_lanes_debug.png

python3 full_analytics_pipeline_production.py /workspace/input/video1.mp4 \
  --pgie-config /workspace/dstest1_pgie_config.txt \
  --tracker-config /workspace/tracker_config.txt \
  --analytics-config /workspace/output/video1_nvdsanalytics_config.txt \
  --output-video /workspace/output/video1_analytics_output.mp4 \
  --output-csv /workspace/output/video1_traffic_metrics.csv \
  --lane-stats-csv /workspace/output/video1_lane_stats.csv \
  --road-stats-csv /workspace/output/video1_road_stats.csv \
  --lane-timeseries-csv /workspace/output/video1_lane_timeseries.csv \
  --road-timeseries-csv /workspace/output/video1_road_timeseries.csv
```

## 20. Minimal recommendation for quick testing

If your goal is just to get results quickly, do this:

1. Launch `g4dn.xlarge`
2. Install driver
3. Install Docker + NVIDIA Container Toolkit
4. Pull DeepStream container
5. Mount your code and video into container
6. Run the 3 scripts in sequence
7. `scp` outputs back to local

## 21. Optional next step

Once this works, the next useful document would be a **one-command shell script** that runs all three stages automatically for a given video.
