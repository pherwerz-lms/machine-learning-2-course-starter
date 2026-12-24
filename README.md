# Machine learning 2: the course folder

These files belong to the course "Machine learning 2: Deep learning with PyTorch" by pherwerz. Kasuwa, Kora Foods, their people and all messages are invented.

| File or folder | What it is for |
| --- | --- |
| `requirements.txt` | the exact versions of all libraries, for Python 3.12 or 3.13: `pip install -r requirements.txt` in a virtual environment |
| `check_install.py` | says whether everything works: `python check_install.py` |
| `kit.py` | small helpers: they load the data, and they hold the training loop that you write in module 3 |
| `data/` | photos of clothes, satellite photos and short messages |
| `practice/` | scripts for some of the practices. Four of them have a mistake on purpose |
| `project/` | the templates for your project, and a small program that looks it over before you hand it in |
| `Dockerfile` | only for computers on which PyTorch cannot be installed, such as a Mac with an Intel chip |
| `SHA256SUMS.txt` | the fingerprints of the data files. On Linux, `sha256sum -c SHA256SUMS.txt` shows whether one was changed |

Keep your own scripts in this folder, beside `kit.py`. The lesson "Setting up: PyTorch on your own computer" explains each step. The whole folder has about 14 MB. The libraries need about 1.5 GB more.

## Where the data come from

- `data/clothes.npz`: 10,000 of the 70,000 photos of [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando SE, 1,000 of each kind, chosen with a fixed seed and split into 8,000, 1,000 and 1,000. The photos themselves were not changed. MIT licence, see below.
- `data/photos.npz`: 1,000 of the 27,000 satellite photos of [EuroSAT](https://github.com/phelber/EuroSAT), 100 of each kind, chosen with a fixed seed and split into 600, 200 and 200. The photos themselves were not changed. MIT licence, see below. The authors ask that their work is named: Patrick Helber, Benjamin Bischke, Andreas Dengel, Damian Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019. The photos were taken by the Sentinel-2 satellites of the European Copernicus programme.
- `data/messages.csv`: 2,000 short messages, made up for the course by a program.
- The digits of modules 3 to 5 come with scikit-learn: [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, licence CC BY 4.0.

## The MIT licence of the two sets of photos

Fashion-MNIST: Copyright © 2017 Zalando SE, https://tech.zalando.com

EuroSAT: Copyright (c) 2023 Patrick Helber

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Licence

The code and the invented data in this repository are under the MIT licence: see `LICENSE`. You may copy, change and publish them, as long as the notice stays. Material that comes from others keeps its own licence, as named above.
