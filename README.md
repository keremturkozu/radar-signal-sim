# Radar Signal Simulation & Analysis

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🇹🇷 Türkçe

Bu proje, radar sinyali simülasyonu ve analizi için Python tabanlı bir araçtır. Sahte radar sinyalleri üretir, gürültü ekler ve FFT ile frekans domeni analizi yapar.

### Özellikler
- **Sinyal Üretimi**: CW (sabit ton), Darbe, FMCW (lineer chirp)
- **Gürültü Ekleme**: AWGN gürültü ile istenen SNR değerinde
- **Sinyal İşleme**: FFT, pencereleme (Hann), spektrum analizi
- **Analiz**: SNR hesaplama, tepe tespiti, güç spektrumu
- **Görselleştirme**: Zaman domeni, frekans domeni grafikleri
- **Arayüz**: CLI ve Jupyter notebook desteği

### Kurulum
```bash
git clone https://github.com/username/radar-signal-sim.git
cd radar-signal-sim
pip install -r requirements.txt
```

### Kullanım
```bash
# CLI ile çalıştırma
python src/main.py --signal_type cw --frequency 1000 --snr 20

# Jupyter notebook
jupyter notebook notebooks/radar_simulation.ipynb
```

---

## 🇺🇸 English

This project is a Python-based tool for radar signal simulation and analysis. It generates synthetic radar signals, adds noise, and performs frequency domain analysis using FFT.

### Features
- **Signal Generation**: CW (continuous wave), Pulse, FMCW (linear chirp)
- **Noise Addition**: AWGN noise with desired SNR values
- **Signal Processing**: FFT, windowing (Hann), spectrum analysis
- **Analysis**: SNR calculation, peak detection, power spectrum
- **Visualization**: Time domain, frequency domain plots
- **Interface**: CLI and Jupyter notebook support

### Installation
```bash
git clone https://github.com/username/radar-signal-sim.git
cd radar-signal-sim
pip install -r requirements.txt
```

### Usage
```bash
# Run via CLI
python src/main.py --signal_type cw --frequency 1000 --snr 20

# Jupyter notebook
jupyter notebook notebooks/radar_simulation.ipynb
```

## 📁 Project Structure
```
radar-signal-sim/
├── src/                    # Source code
│   ├── __init__.py
│   ├── main.py            # CLI entry point
│   ├── signal_generator.py # Signal generation functions
│   ├── noise_adder.py     # Noise addition utilities
│   ├── signal_processor.py # FFT and signal processing
│   └── visualizer.py      # Plotting functions
├── notebooks/              # Jupyter notebooks
│   └── radar_simulation.ipynb
├── examples/               # Example scripts
│   └── basic_example.py
├── tests/                  # Unit tests
├── requirements.txt        # Dependencies
├── LICENSE                 # MIT License
└── README.md              # This file
```

## 🚀 Quick Start

1. **Clone the repository**
2. **Install dependencies**: `pip install -r requirements.txt`
3. **Run basic example**: `python examples/basic_example.py`
4. **Explore notebook**: `jupyter notebook notebooks/radar_simulation.ipynb`

## 📊 Example Output

The tool generates:
- Time domain signal plots
- Frequency domain spectrum plots
- SNR analysis results
- Signal quality metrics

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
