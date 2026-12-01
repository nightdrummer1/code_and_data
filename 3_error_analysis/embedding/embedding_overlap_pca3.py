"""1-NN label mixing in train-fitted, whitened three-dimensional PCA.

Uses the same training-only StandardScaler/PCA protocol as validation_run_label_kde_overlap.py.
Default: query and reference points both come from each configuration's pooled training set.
Use --split test to reproduce the earlier held-out analysis. Outputs stay separate.
"""
from pathlib import Path
import hashlib
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist

BASE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['train','test'],default='train')
    args=parser.parse_args()
    OUT=BASE/('embedding_overlap_pca3_train' if args.split=='train' else 'embedding_overlap_pca3')
    OUT.mkdir(exist_ok=True)
    chosen=json.loads((BASE/'chosen.json').read_text())
    rows=[]; phase_rows=[]; sample_rows=[]; sources=[]
    for system,dev in chosen.items():
        source=BASE/f'{system}_result'/dev/'result.json'
        raw=source.read_bytes(); run=json.loads(raw)
        train=np.asarray(run['train_embedding'],dtype=float)
        query=np.asarray(run[f'{args.split}_embedding'],dtype=float)
        y=np.asarray(run[f'{args.split}_label'],dtype=int)
        if args.split=='train':assert np.array_equal(query,train)
        scaler=StandardScaler().fit(train)
        pca=PCA(n_components=3,whiten=True,svd_solver='full').fit(scaler.transform(train))
        z=pca.transform(scaler.transform(query))
        assert z.shape==(len(y),3) and np.isfinite(z).all()
        assert min(pca.explained_variance_)>1e-12
        # Exhaustive blockwise search: exact distances, bounded memory, self excluded.
        j=np.empty(len(y),dtype=int); nearest=np.empty(len(y))
        for start in range(0,len(y),256):
            end=min(start+256,len(y)); d=cdist(z[start:end],z)
            d[np.arange(end-start),np.arange(start,end)]=np.inf
            j[start:end]=d.argmin(axis=1)
            nearest[start:end]=d[np.arange(end-start),j[start:end]]
        assert np.all(j!=np.arange(len(y)))
        conflict=y!=y[j]
        row={'test_system':system,'dev_system':dev,'split':args.split,'n_samples':len(y),'conflict_rate':float(conflict.mean()),
             'mean_nn_distance_same_label':float(nearest[~conflict].mean()),
             'mean_nn_distance_different_label':float(nearest[conflict].mean()) if conflict.any() else None,
             'pca_variance_retained':float(pca.explained_variance_ratio_.sum())}
        for c in (1,2,3):
            mask=y==c
            if mask.any():phase_rows.append({'test_system':system,'dev_system':dev,'phase':c,'n_samples':int(mask.sum()),'conflict_rate':float(conflict[mask].mean())})
        rows.append(row)
        for i in range(len(y)):
            sample_rows.append({'test_system':system,'dev_system':dev,'split':args.split,'row_index':i,'label':int(y[i]),'nearest_row_index':int(j[i]),'nearest_label':int(y[j[i]]),'conflict':bool(conflict[i]),'distance':float(nearest[i])})
        sources.append({'system':system,'path':str(source),'sha256':hashlib.sha256(raw).hexdigest(),'explained_variance_ratio':pca.explained_variance_ratio_.tolist()})
    df=pd.DataFrame(rows); phase=pd.DataFrame(phase_rows); sample=pd.DataFrame(sample_rows)
    df.to_csv(OUT/'by_system.csv',index=False)
    phase.to_csv(OUT/'by_system_phase.csv',index=False)
    sample.to_csv(OUT/'sample_neighbors.csv',index=False)
    three=phase[phase.phase==3]
    summary={'split':args.split,'n_configurations':len(df),'n_sample_occurrences':len(sample),'mean_conflict_rate':float(df.conflict_rate.mean()),
             'three_phase_mean':float(three.conflict_rate.mean()),'three_phase_max':float(three.conflict_rate.max()),
             'three_phase_max_test_system':str(three.loc[three.conflict_rate.idxmax(),'test_system']),
             'three_phase_max_dev_system':str(three.loc[three.conflict_rate.idxmax(),'dev_system']),
             'three_phase_configuration_count':len(three),
             'distance_different_label':float(sample.loc[sample.conflict,'distance'].mean()),
             'distance_same_label':float(sample.loc[~sample.conflict,'distance'].mean()),
             'pca_variance_min':float(df.pca_variance_retained.min()),'pca_variance_max':float(df.pca_variance_retained.max())}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'run_metadata.json').write_text(json.dumps({'protocol':{'dimension':3,'query_field':f'{args.split}_embedding','reference_field':f'{args.split}_embedding','label_field':f'{args.split}_label','scaler_fit':'training embeddings only','pca_fit':'standardized training embeddings only','whiten':True,'neighbour':'Euclidean 1-NN within each configuration and selected split; diagonal excluded; first row index resolves exact ties','aggregation':'equal-weight configuration means for conflict rates; pooled sample occurrences for conditional distances; configurations reuse compositions and are not independent datasets','class_labels':'used only after unsupervised PCA for neighbourhood statistics','scope':'projected-space label mixing, not Bayes error or proof of information loss in full representation'},'sources':sources},ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
