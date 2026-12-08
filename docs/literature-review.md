# Literature Review & Reference Survey

> **Project:** Early Warning of Social Media Account Compromise Risk  
> **Supervisor:** Assoc Prof Shu Liu  
> **Related Document:** [Project Proposal](S.Liu-Early%20Warning%20of%20Social%20Media%20Account%20Compromise%20Risk.md) | [Project Roadmap](roadmap.md)

---

## 1. Executive Summary

The project proposal anchors its research direction in two key papers from the graph-based social media security literature—**TwiBot-22** (NeurIPS 2022) and **CACL** (ACL 2024 Findings)—while targeting an industrial and academic challenge: **early warning of compromised social media accounts** under **heterogeneous multi-source data** and **severe class imbalance**.

A critical conceptual insight from surveying this literature is the bridge between the two cited references and the target problem:
- **Both core references focus on social media bot detection** using large-scale heterogeneous graphs, multi-modal features (profile metadata, tweet text, social relations), and graph contrastive learning.
- **Compromised (hijacked) accounts** differ from purely synthetic bots: they originate as legitimate human accounts whose behavioral, linguistic, or relational patterns abruptly drift after account takeover (ATO).
- Consequently, this project can build directly upon the **heterogeneous graph benchmarks and community-aware contrastive learning paradigms** of TwiBot-22 and CACL, while extending them with **imbalance-aware learning objectives**, **multi-source behavioral/temporal fusion**, and **early-warning risk scoring** tailored to account compromise scenarios.

---

## 2. Deep Dive into Proposal References

### 2.1 Reference [1]: TwiBot-22 (NeurIPS 2022)

- **Full Citation:** Feng, S., Tan, Z., Wan, H., Wang, N., Chen, Z., Zhang, B., Zheng, Q., Zhang, W., Lei, Z., Yang, S., Feng, X., Zhang, Q., Wang, H., Liu, Y., Bai, Y., Wang, H., Cai, Z., Wang, Y., Zheng, L., Ma, Z., Li, J., & Luo, M. (2022). *TwiBot-22: Towards Graph-Based Twitter Bot Detection.* Advances in Neural Information Processing Systems (NeurIPS 2022, Datasets and Benchmarks Track), 35, 35254–35269.
- **Official Repository:** <https://github.com/LuoUndergradXJTU/TwiBot-22>

#### Problem & Motivation
Prior social bot detection datasets (e.g., Cresci-15, Cresci-17, TwiBot-20) suffered from three major bottlenecks:
1. **Limited scale**, restricting the evaluation of deep graph models in realistic platform conditions.
2. **Incomplete graph structures**, typically restricted to simple homogeneous user–user follow edges.
3. **Noisy annotation quality**, caused by heuristic rules or inconsistent crowdsourcing, resulting in elevated false-positive rates and poor generalization to evolving attacks.

#### Dataset Scale & Heterogeneous Schema
TwiBot-22 models the Twitter ecosystem as a large-scale **Heterogeneous Information Network (HIN)**:
- **Labeled Users:** **1,000,000** accounts in total:
  - **Human accounts:** 860,057 (86.01%)
  - **Bot accounts:** 139,943 (13.99%)
  - **Class Imbalance Ratio:** ~**6.15 : 1** (human-to-bot), much closer to real-world skew than earlier balanced benchmarks.
- **Full Graph Scale:** Over **92.9 million nodes** and **170.1 million edges** across all entity and relation types.
- **4 Entity (Node) Types:** Users, Tweets, Lists, and Hashtags.
- **14 Relation (Edge) Types:** Multi-relational interactions including *following*, *followers*, *post*, *retweet*, *mention*, *like*, *pinned*, *listed/membership*, *discuss/hashtag*, etc.
- **Multi-Source Features:**
  - *User Metadata:* numerical and categorical profile attributes (account age, follower/following ratios, status counts, verification, default profile flags).
  - *Textual Content:* user bios/descriptions and historical tweets (typically encoded via pre-trained language models such as RoBERTa).
  - *Graph Structure:* heterogeneous neighborhood connectivity.
- **Annotation Strategy:** Two-stage controlled network expansion combined with a **weak-supervision learning strategy** that aggregates expert annotations and diverse labeling signals to reduce label noise.

#### Standardized Benchmark Framework
The TwiBot-22 repository provides a unified evaluation suite across **9 datasets** and **35 re-implemented baselines**, grouped into:
1. **Feature-based / Traditional ML:** Random Forest, XGBoost, AdaBoost, Botometer-style engineered features.
2. **Text / Deep Learning Models:** BiLSTM, CNN, and Transformer-based user/tweet encoders.
3. **Graph Neural Networks (GNNs):** Homogeneous GNNs (GCN, GAT, GraphSAGE) and Heterogeneous/Relational GNNs (RGCN, HAN, HGT, BotRGCN, RGT).

#### Practical Takeaways for This Project
- **Why it is cited:** TwiBot-22 directly supports the proposal's critique of rule-based / single-source detectors and provides the de facto standard benchmark and modular codebase for multi-source graph-based account risk detection.
- **Engineering constraint:** Full TwiBot-22 is extremely large (tens of gigabytes on disk; heavy GPU memory footprint for full-graph message passing). For iterative development on limited hardware, prototyping on **TwiBot-20**, **MGTAB**, or a **connected subgraph / sampled neighborhood (NeighborLoader / HGTLoader)** of TwiBot-22 is strongly advisable before scaling to the full benchmark.

---

### 2.2 Reference [2]: CACL (ACL 2024 Findings)

- **Full Citation:** Chen, S., Feng, S., Liang, S., Zong, C.-C., Li, J., & Li, P. (2024). *CACL: Community-Aware Heterogeneous Graph Contrastive Learning for Social Media Bot Detection.* Findings of the Association for Computational Linguistics (ACL 2024), 10349–10360.
- **Official Repository:** <https://github.com/SirryChen/CACL>

#### Problem & Motivation
Although heterogeneous GNNs outperform single-source models, CACL identifies three critical weaknesses in existing GNN-based detectors:
1. **Neglect of intrinsic community structure:** Social networks naturally cluster into topical/interest communities. Standard message passing aggregates neighbors indiscriminately, causing **over-smoothing**.
2. **Heterophily & camouflaged adversaries:** Malicious or compromised accounts intentionally follow or interact with benign users within the same community to camouflage themselves. As a result:
   - **Hard Negatives:** Different-class nodes (benign vs. malicious) residing in the *same* community acquire deceptively similar representations.
   - **Hard Positives:** Same-class nodes residing in *different* communities drift far apart in embedding space.
3. **Limited generalization under noisy/evolving graph structures.**

#### Core Architecture & Methodology
Implemented in **PyTorch** and **PyTorch Geometric (PyG)** (supporting backbones such as **GAT**, **GraphSAGE**, and **HGT**), CACL combines four pillars:
1. **Heterogeneous Graph Construction:** Integrates multi-modal user features (profile metadata + PLM text embeddings) over multi-relational edges.
2. **Community-Aware Detection Module:** Applies graph community detection (e.g., random-walk-based clustering) to partition the social graph into structural communities.
3. **Hard Sample Mining & Supervised Graph Contrastive Learning (GCL):**
   - Explicitly mines **hard negatives** (different class, same community) and pushes their embeddings apart.
   - Explicitly mines **hard positives** (same class, different communities) and pulls their embeddings together.
   - Jointly optimizes the supervised contrastive objective with the classification loss to sharpen decision boundaries and alleviate over-smoothing.
4. **Adaptive Graph Enhancement:** Uses structure/feature augmentation to improve robustness against noisy or adversarial connections.

#### Experimental Setup & Benchmarks
- Evaluated on **Cresci-15**, **TwiBot-20**, and **TwiBot-22**.
- Evaluated primarily with **Accuracy**, **F1-score**, and **MCC (Matthews Correlation Coefficient)**—where F1 and MCC are particularly informative under class imbalance.

#### Practical Takeaways for This Project
- **Direct relevance to compromised accounts:** A compromised account *inherently* behaves like an extreme **hard negative** in community space—because it retains the genuine user's historical community and social ties while exhibiting malicious post-takeover activity. CACL's community-aware hard-sample contrastive learning is therefore a strong foundational backbone for account compromise detection.
- **Clear gaps to extend:** CACL is formulated for *static* binary bot classification rather than *temporal early warning*, and it does not explicitly optimize for *extreme class imbalance* (e.g., <1%–5% compromised accounts) or *calibrated risk scoring* required for industrial risk-based authentication.

---

## 3. Bridging Bot Detection to Compromised Account Early Warning

To fulfill the project title (**Early Warning of Social Media Account Compromise Risk**), our literature review must also account for three adjacent research threads beyond References [1] and [2]:

### 3.1 Compromised Account Detection vs. Social Bot Detection

| Dimension | Social Bot Detection | Compromised Account (ATO) Detection |
| :--- | :--- | :--- |
| **Account Origin** | Synthetic/automated from creation | Legitimate human account later hijacked |
| **Primary Signal** | Profile anomalies, repetitive automation, botnet topology | **Behavioral drift**, stylometric/authorship shift, abrupt activity or interaction change |
| **Graph Challenge** | Camouflaged bots infiltrating human communities (heterophily) | Hijacked user *already belongs* to a legitimate community (extreme structural camouflage) |
| **Operational Goal** | Offline or periodic account classification | **Early warning** (flagging risk after the first few anomalous actions with low FPR) |
| **Class Balance** | Moderately imbalanced (~14% bots in TwiBot-22) | Severely imbalanced (often <1%–5% compromised accounts in production) |

Representative works on compromised account early detection include:
- **COMPA** (Egele et al., NDSS 2013): Behavioral profile modeling across message content, time, and client metadata to detect sudden anomalies on Twitter/Facebook.
- **CADET / Behavioral-Drift Frameworks** (VanDam et al.): Modeling multi-view behavioral consistency across user posting histories.
- **CAUTE** (Compromised Account User Tweet Encoder): Dual-encoder neural architecture (`tweet2user` and `user2tweet`) designed specifically for **early detection** using joint user–post representations and reconstruction/residual anomalies, enabling detection after very few malicious posts.

### 3.2 Benchmark Datasets & Compromise Evaluation Protocols

Because real platforms (X/Twitter, Meta, Weibo) rarely release raw production ATO logs with device/IP telemetry due to privacy constraints, academic research relies on a two-tier dataset strategy:

| Dataset | Labeled Users | Imbalance (Human : Malicious) | Relations / Modalities | Best Use in This Project |
| :--- | :---: | :---: | :--- | :--- |
| **TwiBot-22** [1] | 1,000,000 | 86.0% : 14.0% (~6.15:1) | 4 node types, 14 edge types, metadata + tweets | Primary large-scale heterogeneous benchmark |
| **TwiBot-20** | 11,826 labeled (229,580 total) | 44.3% : 55.7% | Follow/friend edges, metadata + tweets | Fast prototyping & CACL reproduction |
| **MGTAB** (Shi et al., 2023) | 10,199 labeled (+400k unlabeled) | 73.1% : 26.9% (~2.71:1) | 7 relation types (follow, friend, mention, reply, quote, URL, hashtag), metadata + LaBSE embeddings | Compact multi-relational heterogeneous testing (`GraphDetec/MGTAB`) |
| **Cresci-15** | 5,301 | 36.8% : 63.2% | Follow/friend edges, metadata + tweets | Sanity check & CACL cross-benchmark validation |
| **Semi-Synthetic Early-Warning / ATO Protocol** | Derived from TwiBot-20/22 or MGTAB | Controlled (e.g., 1%, 5%, 10%) | Historical benign window + injected anomalous/compromised tweets & edges | Directly evaluates **early warning**, **behavioral drift**, and **extreme class imbalance** |

> **Important Note on Dataset Scope:** Confirm early with **Assoc Prof Shu Liu** whether the supervisor/lab provides an internal or pre-processed dataset (e.g., containing login/session logs or pre-extracted TwiBot-22 features), or if the project will run on public benchmarks (`TwiBot-20`, `MGTAB`, `TwiBot-22`) plus a controlled early-warning / compromise-simulation benchmark.

### 3.3 Handling Severe Class Imbalance in Heterogeneous Graphs

Standard tabular oversampling (e.g., naive SMOTE) violates graph topology. Key deep learning objectives and graph techniques relevant to the proposal's emphasis on class imbalance include:
1. **Loss-Level Objectives (Cleanest & Most Modular):**
   - **Focal Loss:** Down-weights easy majority-class samples so gradients concentrate on hard minority (compromised) accounts.
   - **Class-Balanced Loss / Logit Adjustment (Menon et al., ICLR 2021) / LDAM Loss:** Adjusts class margins or logits based on class priors to prevent minority-class boundary collapse.
   - **Imbalance-Aware Supervised Contrastive Loss:** Combines CACL's community-aware hard-sample mining with re-weighted minority prototypes or temperature scaling so minority-class clusters do not collapse.
2. **Graph-Level Augmentation / Oversampling:**
   - **GraphSMOTE / OS-GNN:** Interpolates minority nodes in the learned embedding space and uses an edge predictor to synthesize topologically plausible connections.
3. **Evaluation Metrics for Imbalanced Early Warning:**
   - Avoid relying solely on Accuracy. Prioritize **AUPRC (PR-AUC)**, **Minority-class F1**, **Macro-F1**, **MCC**, **Recall at fixed low FPR** (e.g., Recall@1%FPR / Recall@5%FPR, critical for industrial risk control), and **Early Detection Accuracy / Latency** (performance given only the first $k \in \{1, 3, 5, 10\}$ post-compromise actions).

---

## 4. Identified Research Gaps & Potential Contributions

Synthesizing References [1]–[2] and the project proposal highlights four concrete, thesis-worthy contribution directions:

1. **Multi-Source Heterogeneous Feature Fusion:** Designing an adaptive modality fusion mechanism (e.g., cross-modal gating or attention over profile metadata, temporal tweet embeddings, and heterogeneous graph neighborhoods) that remains robust when individual sources are noisy or missing.
2. **Temporal / Behavioral-Drift Awareness for Early Warning:** Extending static heterogeneous GNNs (like CACL/HGT/RGCN) to compare a user's *recent activity window* against their *historical behavioral baseline*, enabling early-warning risk scoring before large-scale malicious activity accumulates.
3. **Imbalance-Aware Community-Contrastive Learning Objective:** Coupling CACL-style community hard-sample mining with imbalance-aware objectives (e.g., Logit-Adjusted / Focal classification loss + class-balanced supervised contrastive loss) and systematically benchmarking performance across realistic minority ratios (14% down to 1%).
4. **Calibrated Risk Scoring & Low-FPR Operating Points:** Producing well-calibrated compromise risk probabilities (e.g., via temperature scaling) suitable for tiered industrial actions (step-up MFA vs. account lock), directly addressing the proposal's *Industrial Relevance*.
