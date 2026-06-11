# Dog Bark Fingerprinting Experiments

## Project Goal

This project tests whether individual dogs can be identified from bark vocalizations.

The goal is **dog fingerprinting**, not breed classification. Given a bark clip, the model predicts which specific dog produced the sound.

The long-term goal is to combine audio fingerprinting with visual dog tracking so that, in a video with a few known dogs, the system can identify which dog is barking.

---

## Dataset

Dataset source: **DogSpeak**

Clean benchmark used in these experiments:

- **71 dogs**
- **10,267 bark clips**
- **7,182 train clips**
- **3,085 test clips**
- **5 breeds**

Breed distribution:

| Breed | Dogs |
|---|---:|
| Shiba Inu | 23 |
| Husky | 17 |
| Chihuahua | 11 |
| Pitbull | 11 |
| German Shepherd | 9 |

Each clip contains:

- dog ID
- breed
- sex
- train/test split
- wav filepath

Random chance for 71-way classification is about **1.4%**.

---

## Main Feature Extractors Tested

| Feature Extractor | Accuracy |
|---|---:|
| Dog2Vec | 51.47% |
| MFCC | 42.11% |
| eGeMAPS | 33.55% |
| WavLM | 28.75% |
| HuBERT | 27.59% |
| GeMAPS | 27.33% |
| ECAPA-TDNN | 25.32% |

### Finding

Dog2Vec is the strongest single feature extractor. Human speech models such as WavLM, HuBERT, and ECAPA-TDNN did not transfer well to dog identity recognition.

---

## Classifier Baselines

Using Dog2Vec embeddings:

| Classifier | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 53.32% | 53.59% |
| Linear SVM | 53.10% | 53.40% |
| Weighted Cosine Similarity | 45.32% | 44.25% |
| Naive Bayes | 45.06% | 45.11% |

---

## Feature Fusion Results

MFCC adds complementary information to Dog2Vec.

| Feature Set | Best Accuracy |
|---|---:|
| Dog2Vec | ~51–54% |
| Dog2Vec + MFCC | 60.16% |
| Dog2Vec + MFCC + Pitch/Spectral | 61.20% |

Pitch/spectral features include:

- F0 / pitch statistics
- voicing probability
- spectral centroid
- spectral bandwidth
- spectral rolloff
- spectral flatness
- zero crossing rate
- RMS energy

---

## Advanced Fingerprinting Experiments

| Method | Accuracy |
|---|---:|
| PVP-style GMM profiles | 45.25% |
| Bark-type experts | 57.05% |
| Multiscale fingerprint network | 60.91% |
| Prototypical network | 62.46% |
| Contrastive Dog2Vec + MFCC | 63.44% |
| ArcFace Dog2Vec + MFCC | 63.60% |
| ArcFace + Center Loss | 63.44% |
| Contrastive Dog2Vec + MFCC + Pitch/Spectral | 63.50% |
| ArcFace Dog2Vec + MFCC + Pitch/Spectral | **64.18%** |

---

## Current Best Model

Best result so far:

```text
Dog2Vec + MFCC + Pitch/Spectral
→ ArcFace metric learning
→ Linear SVM

