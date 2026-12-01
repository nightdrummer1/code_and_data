# =========================================================
# Conditional shift analysis
# Nearest Neighbor Label Entropy
# Cross-system Label Consistency
# =========================================================

import os
import json
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from baseline_background import enable_red_fade_background
enable_red_fade_background()
plt.rcParams['font.family'] = 'Times New Roman'
import seaborn as sns

from sklearn.neighbors import NearestNeighbors
from scipy.stats import entropy



# ==============================
# Load self embedding
# ==============================

BASE = os.path.dirname(os.path.abspath(__file__))


systems = []
embeddings = {}
labels = {}


for entry in sorted(os.listdir(BASE)):

    if not entry.endswith("_result"):
        continue


    sys_name = entry.replace("_result","")


    json_path=os.path.join(
        BASE,
        entry,
        "self_result",
        "result.json"
    )


    if not os.path.exists(json_path):
        continue


    with open(json_path,"r") as f:
        data=json.load(f)



    emb=np.array(
        data["train_embedding"]
    )


    lab=np.array(
        data["train_label"]
    )


    embeddings[sys_name]=emb
    labels[sys_name]=lab

    systems.append(sys_name)



print(
    "Loaded systems:",
    systems
)



# =====================================================
# 1. Nearest Neighbor Label Entropy
# =====================================================

def calculate_entropy(
        embedding,
        label,
        k=20
):


    nbr=NearestNeighbors(
        n_neighbors=k+1
    )

    nbr.fit(embedding)


    _,idx=nbr.kneighbors(
        embedding
    )


    entropy_list=[]


    for i in range(len(label)):

        neighbor_labels=label[
            idx[i,1:]
        ]


        values,counts=np.unique(
            neighbor_labels,
            return_counts=True
        )


        probs=counts/counts.sum()


        H=entropy(
            probs,
            base=2
        )


        entropy_list.append(H)



    return np.array(
        entropy_list
    )



entropy_summary=[]


all_entropy=[]


for sys in systems:


    H=calculate_entropy(
        embeddings[sys],
        labels[sys],
        k=20
    )


    all_entropy.extend(H)


    entropy_summary.append(
        {
            "system":sys,
            "mean_entropy":H.mean(),
            "max_entropy":H.max(),
            "std_entropy":H.std()
        }
    )



entropy_df=pd.DataFrame(
    entropy_summary
)


entropy_df.to_csv(
    "embedding_pca/label_entropy_system.csv",
    index=False
)



plt.figure(
    figsize=(7,5)
)


plt.hist(
    all_entropy,
    bins=40
)


plt.xlabel(
    "Nearest Neighbor Label Entropy"
)

plt.ylabel(
    "Count"
)


plt.title(
    "Embedding Local Label Entropy"
)


plt.tight_layout()


plt.savefig(
    "embedding_pca/label_entropy_hist.png",
    dpi=600
)

plt.close()



# =====================================================
# 2. Cross-system label consistency
# =====================================================


def label_consistency(
        emb_A,
        lab_A,
        emb_B,
        lab_B
):


    nbr=NearestNeighbors(
        n_neighbors=1
    )


    nbr.fit(
        emb_B
    )


    _,idx=nbr.kneighbors(
        emb_A
    )


    nearest_labels=lab_B[
        idx[:,0]
    ]


    consistency=np.mean(
        nearest_labels==lab_A
    )


    return consistency



matrix=np.zeros(
    (
        len(systems),
        len(systems)
    )
)



for i,A in enumerate(systems):

    for j,B in enumerate(systems):


        if A==B:

            matrix[i,j]=1

        else:

            matrix[i,j]=label_consistency(
                embeddings[A],
                labels[A],
                embeddings[B],
                labels[B]
            )



consistency_df=pd.DataFrame(
    matrix,
    index=systems,
    columns=systems
)


consistency_df.to_csv(
    "embedding_pca/label_consistency_matrix.csv"
)



plt.figure(
    figsize=(10,8)
)


sns.heatmap(
    consistency_df,
    annot=True,
    fmt=".2f",
    cmap="viridis",
    vmin=0,
    vmax=1
)


plt.title(
    "Cross-system Embedding Label Consistency"
)


plt.tight_layout()


plt.savefig(
    "embedding_pca/label_consistency_heatmap.png",
    dpi=600
)

plt.close()



# =====================================================
# 3. Conflict matrix
# =====================================================


conflict_df=1-consistency_df


conflict_df.to_csv(
    "embedding_pca/label_conflict_matrix.csv"
)



plt.figure(
    figsize=(10,8)
)


sns.heatmap(
    conflict_df,
    annot=True,
    fmt=".2f",
    cmap="Reds",
    vmin=0,
    vmax=1
)


plt.title(
    "Cross-system Conditional Shift\n(Label Conflict)"
)


plt.tight_layout()


plt.savefig(
    "embedding_pca/label_conflict_heatmap.png",
    dpi=600
)


plt.close()



print("Conditional shift analysis finished.")
