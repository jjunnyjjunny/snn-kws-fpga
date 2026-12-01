# snn-kws-fpga — A Full-RTL Spiking Neural Network Accelerator for Low-Power Keyword Spotting on FPGA

A keyword spotter in which the whole path — microphone → integer log-mel front end → VAD → spiking neural network (SNN) → segment decision — is **hand-written integer RTL** in the PL of a Zynq-7020 (Libertron ZSK board, ADAU1761 codec). The PS only provides the 48 MHz clock and initializes the codec over I2C; it never touches the audio.
A Python integer golden model is the reference, and the RTL **matches it bit for bit** (simulation regression with 0 mismatches + golden-feature injection on the board).

- **Dataset:** Google Speech Commands v2, 12 classes (yes/no/stop/go/up/down/left/right/on/off + silence + unknown)
- **Model (M3k3):** 4 causal spiking TCN layers (K = 3, dilation 1/2/4/8, 64 channels) + FC 64→12; integer LIF `v ← v − (v >> 3) + I` with subtractive reset; 31-frame (310 ms) receptive field without recurrence; 45,312 8-bit weights trained with surrogate gradients, QAT and knowledge distillation from a 48-ch DS-CNN
- **Front end:** 16 kHz, 30 ms Hann window / 10 ms hop, FFT512 (18-bit), 257-bin power, 40 sparse mel bands, linear + 5-bit LUT log2 → 8-bit features (correlation 0.99999 with float log-mel)
- **Decision:** the SNN runs only inside segments opened by a frame-energy hysteresis VAD (20-frame pre-roll); argmax of the segment sum with a top-2 margin threshold (0 / 2838 / 6212 / 9633, set by switches)
- **Low power:** event-driven serial core (one accumulator, zero-input skipping, weight rows read only for spiking inputs, no DSP in the SNN core) and two BUFGCE clock gates (front end / SNN core) in a single 48 MHz domain

Demo video: https://drive.google.com/file/d/1R1LHB-HFQxO7KCmjMQhrcChLzLRV3T3r/view?usp=sharing

## 1. System architecture

![Figure 1. System architecture](snn/docs/figures/final/fig01_system_block.png)

24-bit PCM from the codec over I2S → integer front end (40 8-bit features per frame) → VAD (E1 = Σ features) → SNN core → segment decision → beep / LED. BUFGCE #1 clocks the front end only while a frame is processed, BUFGCE #2 clocks the SNN core only inside VAD segments, and a 3-cycle handover keeps the two clocks from ever running together. The weight ROM (23 BRAM18K, `.mem`) is generated from the golden model, so a new model needs only a ROM swap. All figures with captions are in [`snn/docs/figures/final/index.md`](snn/docs/figures/final/index.md).

## 2. Repository layout

```
snn/
  frontend/   Integer front-end golden model (frontend_ref.py, fe_config.py), ROM generation (export_roms.py), verification
  golden/     SNN integer golden (snn_int_ref.py), full-pipeline golden (pipeline_int_ref.py), .mem/vector generation
              vectors/  Golden vectors for RTL regression (12 final-ROM m3k3 clips + streaming, pipeline and activity streams)
  models/     PyTorch training models (LIF, QLinear, M3k3); baseline/ DS-CNN comparison models
  data/       Dataset → integer-feature npz (make_dataset.py), split lists (filelist_*.json)
  train_snn.py, run_*.sh   Training (float → 8-bit QAT+KD), per-week run scripts
  eval/       Stream/VAD evaluation (vad_eval.py), detection curves, confusion matrices, level sweeps, playback scoring
              (playback_score.py, playback_compare.py), power-log analysis (power_log_analyze.py), rail currents (power_rails.py)
  rtl/        Hand-written Verilog: kws_top.v (top), fe/ (front end), snn_core.v · lif_update.v · row_acc.v …,
              vad.v, preroll_buf.v, decision_seg.v, clk_gate_buf.v (BUFGCE gating); OOC synthesis tcl/xdc, Yosys scripts
  tb/         Icarus/Verilator testbenches and regression scripts (clips, streaming, front end, pipeline, activity)
  rom/        Final ROM (U2, prefix m3k3) — 14 .mem files + front-end ROMs (Hann, twiddle, mel40, log2), format README
  board/pkg/  Board package: user_logic.v (replacement for the reference design's user_logic), ila_kws.xdc,
              build_bitstream.tcl, vitis_xsct.tcl, codec init C (reg_set_init_16k_v0/vA/vB/vC.c), power-flow tcl,
              board procedures (BOARD_STEP1/2.md)
  board/play/ Playback-test generation (make_playback_test.py), answer key, digital golden results, calibration-tone wav
  board/results/  Board playback-test scoring (R0/R2/R0b), per-slot comparison, power-log template
  docs/       Report figure scripts; figures/final/ final PNGs + captions
  results/    Run summary (summary.md), Vivado implementation and power (vivado_impl.md), model comparison, confusion json
```

**Dependencies (not included in this repository):** the Speech Commands v2 dataset, training checkpoints (.pt), Vivado/Vitis build outputs, and the **Libertron ZSK audio reference design** (`ZSK_Design_Top.v`, `adau1761_interface.v`, I2S, constraints, codec init C). To build for the board, take that reference design, replace only `user_logic` with `board/pkg/user_logic.v`, and apply `board/pkg/ZSK_Design_Top.v.diff` to the top level.

## 3. Reproduction

Environment: Python 3.11, PyTorch (CUDA), numpy, soundfile, librosa; Icarus Verilog 13 / Verilator 5 (simulation); Vivado/Vitis 2023.2 (board). Run every command from the repository root (the scripts assume `snn/...` paths).

1. **Integer golden model and ROMs**
   ```
   python snn/frontend/export_roms.py             # front-end ROMs (.mem)
   python snn/frontend/verify_frontend.py --n 100 # check the integer front end against the float reference
   ```
2. **Dataset → features** (pass the Speech Commands v2 path as an argument to `snn/data/make_dataset.py`)
   ```
   python snn/data/make_dataset.py --classes 12 --n_mels 40 --win 480 --aug_copies 2
   ```
3. **Training** (60 float epochs → 8-bit QAT + KD; U2 = 3× unknown data + loss weighting)
   ```
   python snn/train_snn.py --model M3 --k 3 --epochs 60 ...        # see run_week1.sh / run_week4_A.sh
   bash snn/run_qat.sh <float_run>
   python snn/golden/export_snn_mem.py --run snn/runs/<run> --prefix m3k3   # .mem + params.json
   python snn/golden/dump_vectors.py   --run snn/runs/<run> --prefix m3k3   # RTL golden vectors
   ```
   `snn/rom/m3k3_*.mem` in this repository is the final ROM loaded on the board (U2, seed 0), so steps 4 and 5 work even if you skip this step.
4. **RTL simulation** (bit-exact regression against the golden model)
   ```
   cd snn/tb && ./run_all_vecs.sh m3k3 1          # 12 clips, zero-skip on
   cd snn/tb/pipeline && ./run_pipeline.sh ../../golden/vectors/pipeline_v3/stream_0 48   # front end + VAD + SNN + decision
   cd snn/tb/fe && ./run_fe_blocks.sh             # front end, block by block
   cd snn/tb/activity && ./run_activity.sh        # activity and clock-CE duty
   ```
5. **Vivado build and board** (Windows, follow `BOARD_STEP1.md`)
   ```
   vivado -mode batch -source snn/board/pkg/build_bitstream.tcl -tclargs <repo>/snn
   xsct snn/board/pkg/vitis_xsct.tcl <repo>/snn/board/pkg <ws> 16k_vC run      # app with codec setting vC (+26 dB)
   ```
   Switches: SW1·SW0 select the mode (passthrough / golden injection / live / capture), SW3·SW2 the margin, SW5 disables gating, SW6 mutes the beep. The playback test and power logging are described in `BOARD_STEP2.md`; scoring is done with `snn/eval/playback_score.py`.

## 4. Key results

### 4.1 Accuracy (Speech Commands v2 official test set, per clip, 3 seeds)

| Model | 12-class | 10-class | unknown | Notes |
|---|---|---|---|---|
| hls4ml DS-CNN (earlier stage, MFCC) | – | 91.75 % | – | PS computes MFCC |
| DS-CNN 24ch (same integer log-mel input) | 89.08 ± 0.17 % | 91.66 ± 0.20 % | 63.6 % | baseline |
| **SNN M3k3, 8-bit QAT+KD** | **87.67 ± 0.43 %** | **89.59 ± 0.55 %** | 74.9 % | −1.4 / −2.1 %p vs. DS-CNN |
| SNN M3k3 U2 (final ROM, unknown-augmented) | 85.62 ± 0.20 % | – | 91.9 % | board ROM = seed 0 (85.41 %) |

U2 trades clip accuracy for far fewer false alarms on non-keywords; trained the same way, DS-CNN loses about the same (−2.87 %p), and the SNN–DS-CNN gap shrinks to 0.6 %p.

**Model design space** (12-class): feed-forward LIF 77.1 % → recurrent ALIF 60–73 % → 2-tap spiking TCN 84.1 % → **3-tap dilated TCN (M3k3) 87.67 %**.

### 4.2 Resources (Vivado 2023.2, xc7z020clg484-1, 48 MHz, implemented)

| | hls4ml DS-CNN KWS layers (earlier stage) | This design, kws_top (FE + VAD + SNN + decision) | Reduction |
|---|---|---|---|
| LUT / FF | 19,710 / 34,917 | 5,173 / 5,795 | 3.8× / 6.0× |
| BRAM18K / DSP | 111 / 63 | 39 / 9 | 2.8× / 7× |

The comparison includes the front end, which the HLS design did not have (the PS computed MFCC there). All 9 DSPs are in the front end; the SNN core and decision use none. Timing closes at 48 MHz with WNS +3.9 ns. One frame takes 11,493 of the 480,000 cycles available in 10 ms (2.4 %).

### 4.3 Energy, power and latency (estimates)

| | DS-CNN | SNN M3k3 (this design) |
|---|---|---|
| Compute energy per segment (45 nm operation costs) | 0.680 µJ dense · 0.187 µJ with zero skipping | **0.084 µJ** (2.2× below zero-skip DS-CNN) |
| PL dynamic power, vectorless | ≈ 116 mW (hls4ml) | 29 mW |
| PL dynamic power, SAIF (silence / keyword / talk) | – | 21 / 19 / 19 mW without gating → **6.0 / 6.2 / 6.1 mW** with BUFGCE gating (≈ 3.5×) |
| Decision latency after the word ends | 13–47 ms (whole 1 s window, serial) | **0.12–0.35 ms** (newest frame only) |

The savings stack at three levels: the SNN model (2.2× compute energy), the system duty cycle (the SNN is active about 3.9 % of the time in always-on use) and the clock (≈ 3.5× PL dynamic power). All power figures are Vivado model estimates. The ZSK board has no VCCINT shunt, so the expected gating difference (ΔVCCINT ≈ 15.5–17.5 mA, ≈ 1.5–1.9 mA at the 12 V input) can only be checked as a board-input difference; this measurement is future work.

### 4.4 On the board

- **Clock gating (ILA):** at a segment start, vad_active rises at sample 2000 and two cycles later the front-end CE falls and the SNN CE rises; the two enables never overlap. Over a segment the front-end clock runs 12 % and the SNN clock 88 % of the time.
- **Input level:** the board input was about 30 dB below the dataset level ("stop" was heard as "up"). Raising the codec gain by +26 dB (mic boost +20 dB, PGA +6 dB) in the C init code, with the same bitstream, fixed it. Quick test with live speech: 16/20.
- **Playback test** (210 slots of test-clip wav from a PC speaker, codec setting vC, 8 cm; `snn/board/results/`):

| | Margin 0 | Margin 6212 |
|---|---|---|
| Digital golden (same wav), keyword detection | 83.8 % (FA 3/50) | 56.9 % (FA 0/50) |
| Board R0 / R0b | 70.0 % / 72.5 % (FA 9/50 / 6/50) | R2: 41.2 % (FA 1/50) |
| R0–R0b per-slot agreement | 93.8 % | |

Most of the board loss is missed detections of quiet clips under a raised noise floor (−58 vs. −76 dBFS); the golden model changes by less than 1 %p for ±3 dB level shifts, so the acoustic path, not the RTL, is the main cause.

## 5. Authors and attribution
- Beomjun Kim, Sangyeob Kim (advisor) — EASY LAB, School of Integrated Technology, Yonsei University
- Speech Commands v2: Google, CC BY 4.0. The regression vectors in `snn/golden/vectors/` are integer features and PCM derived from clips in this dataset.
- The ZSK board reference design (Libertron) is not included and is required separately to build for the board.
- Code, RTL and documents in this repository: public release for competition submission.
