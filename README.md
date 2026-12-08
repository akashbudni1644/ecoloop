# EcoLoop: Smart E-Waste Collection and Recycling System

**Course:** Environmental Studies and E-Waste Management (BCS508), Sem V ISE/CSE
**Assignment:** Design a Digital Solution for an Environmental Problem

## 1. Problem
E-waste (old phones, chargers, laptops, batteries) is often stored at home, binned, or sold to informal dealers who burn or acid-leach it. This releases lead, mercury and cadmium into soil, water and air, and wastes recoverable metals such as copper, gold and cobalt. People do not know where or how to dispose of e-waste, collection is irregular, and recyclers cannot see where e-waste is building up.

## 2. Proposed solution
EcoLoop is a mobile/web platform connecting households, collection drives and authorised recyclers. A user photographs an old device. The system identifies it, shows a hazard level and safe-handling advice, and books a doorstep pickup or points to the nearest authorised bin. Pickups are clustered by area so trucks only go where enough e-waste has built up, and a dashboard shows hotspots.

What is different from a plain "drop-off locator":
- Photo-based device identification
- Hazard and recovery score with safe-storage advice
- Demand-based clustering of pickups
- Hotspot dashboard for recyclers and local bodies
- Reward points to encourage hand-in

## 3. Technologies
Flask (web app), CNN image classifier (MobileNetV2 fine-tuned with TensorFlow), K-Means clustering (scikit-learn), pandas, GPS and map APIs (OpenStreetMap or Google Maps), QR tags for tracking, SMS/push notifications (planned).

## 4. Input data and sources
| Data | Use | Source |
|---|---|---|
| Labelled device photos | Train and run the classifier | Public datasets (Kaggle, Open Images) and photos collected in the app |
| User location, device, quantity, time slot | Schedule pickups | Entered by user / phone GPS |
| Bin and recycler locations | Show drop-off options | CPCB and state pollution control board lists of authorised recyclers, municipal records |
| Map and road data | Route planning | OpenStreetMap / Google Maps API |
| Collection records | Dashboard | QR scan by collection staff |

The sample CSVs in `data/` are **made-up demo data**.

## 5. How it works: Input → Processing → Output
```mermaid
flowchart LR
  subgraph Input
    A[Device photo]
    B[Location and time slot]
    C[Bin and recycler list]
  end
  subgraph Processing
    D[Identify device: CNN classifier]
    E[Score hazard and value: rules by device type]
    F[Cluster and route: K-Means]
  end
  subgraph Output
    G[Pickup booking or nearest bin]
    H[Hazard tips and reward points]
    I[Hotspot dashboard]
  end
  A --> D --> E --> H
  B --> F --> G
  C --> G
  E --> F
  F --> I
```
At collection, staff scan the pickup QR tag and the records feed the dashboard.

## 6. Expected environmental benefits
1. Less toxic contamination of soil and groundwater (lead, mercury, cadmium).
2. Cleaner air through fewer informal burning sites.
3. Resource recovery (copper, gold, aluminium, cobalt), reducing new mining.
4. Lower transport emissions from clustered, optimised pickup routes.
5. Awareness and behaviour change through hazard scores and rewards.

## 7. Run the demo
```bash
pip install -r requirements.txt
python routing/cluster_pickups.py   # prints clusters and stop order
python app.py                       # open http://127.0.0.1:5000
```
Pages: `/` (book a pickup) and `/dashboard` (hotspot summary).

## Prototype status (honest note)
- **Working:** hazard rules, pickup booking form, K-Means clustering with greedy stop ordering, dashboard (on sample data).
- **Demo stand-in:** without a trained model, device identification falls back to the file name or the dropdown. `model/train_classifier.py` shows how to train the real MobileNetV2 classifier in Google Colab; save it as `model/ecoloop_model.keras` and the app uses it automatically.
- **Planned:** real map routing, QR tracking, SMS alerts, reward redemption.

## Project structure
```
app.py                     Flask demo
model/classify_device.py   device identification (model or fallback)
model/train_classifier.py  training sketch for Colab
routing/cluster_pickups.py K-Means clustering and stop ordering
data/                      sample CSVs and hazard rules
templates/                 HTML pages
```
