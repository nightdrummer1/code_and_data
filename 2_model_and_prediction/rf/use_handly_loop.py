#coding=utf-8
import json
import sys
import io
from copy import deepcopy
from typing import Optional
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import joblib
from tuner_cv import *



warnings.filterwarnings('ignore')

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
class PhaseDiagramPredictor:
    def __init__(self, data_dir='.',dev_mode = False):
        self.data_dir = data_dir
        self.results_dir = '../../results'
        self.ternary_systems = [
            'Co-Cr-Al', 'Co-Ni-Al', 'Co-Ni-Cr',
            'Fe-Co-Al', 'Fe-Co-Cr',
            'Fe-Co-Ni', 'Fe-Cr-Al',
            'Fe-Ni-Al', 'Fe-Ni-Cr',
            'Ni-Cr-Al'
        ]
        # Create results directory
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)


        with open('../../results/result.txt', 'w', encoding='utf-8') as f,\
            open('../../results/log.txt', 'w', encoding='utf-8') as g,\
            open('../../results/feature_sets', 'w', encoding='utf-8') as w  :
            pass

        self.feature = []
        self.models = {}
        self.results = {}

        self.tuner = NineFoldCrossValidateOptunaTuner if dev_mode == False else DevValidateOptunaTuner

        self.dev_mode = dev_mode


    def load_data(self):
        """Load all descriptor data"""
        print("Loading data...")

        # Load Magpie descriptors
        merged_data= pd.read_csv('./All_in_onehot.csv')

        return merged_data



    def prepare_feature_sets(self):
        """Prepare different feature sets as described in the paper"""

        self.feature = [
                      'T', 'Fe', 'Co', 'Ni', 'Cr', 'Al',
                      'GSmagmom range', 'GSmagmom mean',
                      'GSmagmom avg_dev', 'GSvolume_pa range',
                      'GSvolume_pa mean',
                      'GSvolume_pa avg_dev', 'MendeleevNumber range',
                      'MendeleevNumber mean',
                      'MendeleevNumber avg_dev', 'NdValence range',
                      'NdValence mean',
                      'NdValence avg_dev', 'NdUnfilled range',
                      'NdUnfilled mean',
                      'NdUnfilled avg_dev', 'NsValence range',
                      'NsValence mean',
                      'NsValence avg_dev', 'NsUnfilled range',
                      'NsUnfilled mean',
                      'NsUnfilled avg_dev', 'SpaceGroupNumber range',
                      'SpaceGroupNumber mean',
                      'SpaceGroupNumber avg_dev', 'Column range',
                      'Column mean',
                      'Column avg_dev', 'Row range',
                      'Row mean', 'Row avg_dev',
                      'Electronegativity range',
                      'Electronegativity mean',
                      'Electronegativity avg_dev',
                      'Cp_mean', 'Cp_avgdev',
                      'H_mean', 'H_avgdev',
                      'S_mean', 'S_avgdev'
                  ] + ['G binary', 'Label binary', 'G_BCC']
        print("Feature sets prepared:")
        print(f"  : {len(self.feature)} features")

    def train_dev_split(self,test_sys,X_trian:pd.DataFrame,y_trian:pd.DataFrame):

        assert  'ternary_system' in X_trian.columns

        SYSTEMS = [
            "Co-Cr-Al", "Co-Ni-Al", "Co-Ni-Cr", "Fe-Co-Al", "Fe-Co-Cr",
            "Fe-Co-Ni", "Fe-Cr-Al", "Fe-Ni-Al", "Fe-Ni-Cr", "Ni-Cr-Al",
        ]

        normal_sys = [
            "Co-Cr-Al", "Co-Ni-Cr",
            "Fe-Co-Al", "Fe-Co-Cr", "Fe-Co-Ni",
            "Fe-Ni-Al", "Fe-Ni-Cr",
        ]

        odd_sys = ["Fe-Cr-Al", "Co-Ni-Al", "Ni-Cr-Al"]
        if test_sys in normal_sys:
            p_to_p={
                    'Co-Ni-Cr':'Co-Cr-Al',
                    'Fe-Ni-Al':"Fe-Co-Al",
                    # "Fe-Ni-Cr": 'Fe-Co-Cr', #'Co-Ni-Cr'
                    # 'Fe-Co-Cr' : "Fe-Ni-Cr"
                }
            dev_sys = [p_to_p[test_sys]] if test_sys in p_to_p else ['Co-Cr-Al'] if test_sys != 'Co-Cr-Al' else['Fe-Cr-Al']
            train_sys = [s for s in normal_sys + odd_sys if s not in dev_sys and s != test_sys]
        elif test_sys in odd_sys:
            p_to_p_local = {
                'Co-Ni-Al': 'Fe-Cr-Al',
                'Fe-Cr-Al': 'Co-Ni-Al'
            }
            dev_sys = [p_to_p_local[test_sys]] if test_sys != 'Ni-Cr-Al' else ['Fe-Cr-Al', 'Co-Ni-Al']
            train_sys = list(normal_sys) + [i for i in odd_sys if i not in dev_sys and i != test_sys]


        train_mask = X_trian['ternary_system'].isin(train_sys)
        dev_mask = X_trian['ternary_system'].isin([dev_sys])


        re_X_trian = X_trian[train_mask]
        X_dev = X_trian[dev_mask]
        re_y_trian = y_trian[train_mask]
        y_dev = y_trian[dev_mask]


        return re_X_trian,X_dev,re_y_trian,y_dev

    def nested_cross_validation(self, data):
        """Perform nested cross-validation as described in the paper"""
        results = {}
        for test_system in tqdm(self.ternary_systems, desc="Cross-validation"):  # desc用于描述文本。

            print(f"\nTesting on system: \'{test_system}\'")
            with open('../../results/result.txt', 'a+', encoding='utf-8') as f:
                f.write(f'\'{test_system}\':'+'{')

            if not os.path.exists(f'../../results/{test_system}'):
                os.makedirs(f'../../results/{test_system}')
            # Split data
            test_mask = data['ternary_system'] == test_system
            train_data = data[~test_mask]
            test_data = data[test_mask]
            test_data_internal = test_data

            system_results = {}
            newlist = {}

            print(f"Calculating...")
            print(data.columns)
            in_features = test_system.split('-')
            features=deepcopy(self.feature)
            features.append('ternary_system')

            X_train = train_data[features]
            y_train = train_data['n_phases']
            X_test = test_data[features]
            y_test = test_data['n_phases']

            # Model optimization with inner cross-validation
            if self.dev_mode == False:
                best_params, important_feature,features_important = self.tuner(test_system,X_train, y_train).fit()
            else:
                X_train,X_dev,y_train,y_dev = self.train_dev_split(test_system,X_train,y_train)
                best_params, important_feature, features_important = self.tuner(test_system,X_train,y_train,X_dev=X_dev,y_dev = y_dev).fit()

            important_feature.remove('ternary_system')

            # Train final model on all training data
            X_train, X_test = X_train[important_feature], X_test[important_feature]
            features=important_feature
            rfc=RandomForestClassifier(**best_params)
            rfc.fit(X_train, y_train)
            joblib.dump(rfc,f'../../results/{test_system}/test_in_{test_system}.pkl')
            features_important=rfc.feature_importances_



            # Predictions
            y_pred = rfc.predict(X_test)
            y_pred_proba = rfc.predict_proba(X_test)

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            f1_all = f1_score(y_test, y_pred, average=None)

            # Store results
            system_results.update({
                'accuracy': accuracy,
                'f1_score': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'true_labels': y_test.values,
                'model': rfc,
                'features_used': features
            })
            newlist.update({
                'accuracy': accuracy,
                'f1_score': f1_all.tolist(),
                'OOB':rfc.oob_score,
                'features_important': features_important.tolist()
            })
            print(features_important, type(features_important))
            with open('../../results/result.txt', 'a', encoding='utf-8') as f:
                for key in newlist.keys():
                    if key == 'features_important':
                        f.write(f'\'{key}\':np.array({newlist[key]})\n ,\'features_use\':{features}')
                    else:
                        f.write(f'\'{key}\':{newlist[key]},\n')

            with open('../../results/log.txt', 'a', encoding='utf-8') as f:
                f.write(f'!!!{test_system}_体系已经验证完成，\n训练数据{len(train_data)}行'
                        f'\n测试数据{len(test_data)}行，\n精确度：{accuracy:.10f}\n\n')

            print(f"    Accuracy: {accuracy:.3f}, F1-score: {f1:.3f}")
            results[test_system] = system_results
            with open('../../results/result.txt', 'a') as f:
                f.write('},\n')
            # 这一轮循环，值得说道的是这里的f1已经是单独出来的，然后probabilities和predictions使用的都是array类的数据。

            # Save individual system results
            self._save_system_results(test_mask,test_system, system_results, test_data_internal)

        self.results = results

        del results
        gc.collect()

        return 0

    def _save_system_results(self,test_mask, system_name, results, test_data):
        """Save results for individual system"""
        system_dir = os.path.join(self.results_dir, system_name)
        if not os.path.exists(system_dir):
            os.makedirs(system_dir)

        # Save predictions for each feature set
        result_df = test_data[['Fe', 'Co', 'Ni', 'Cr', 'Al', 'n_phases']].copy()
        result_df['predicted_n_phases'] = results['predictions']
        result_df['probability_1phase'] = results['probabilities'][:, 0]
        result_df['probability_2phase'] = results['probabilities'][:, 1]
        result_df['probability_3phase'] = results['probabilities'][:, 2]

        result_df.to_csv(
            os.path.join(system_dir, f'predictions.csv'),
            index=False
        )
        test_mask.to_csv(os.path.join(system_dir, f'mask.csv'),index = False)

    def aggregate_results(self):
        """Aggregate results across all systems"""
        aggregated = {}

        accuracies = []
        f1_scores = []

        for system in self.ternary_systems:
            accuracies.append(self.results[system]['accuracy'])
            f1_scores.append(self.results[system]['f1_score'])

        if accuracies:
            aggregated = {
                'mean_accuracy': np.mean(accuracies),
                'std_accuracy': np.std(accuracies),
                'mean_f1': np.mean(f1_scores),
                'std_f1': np.std(f1_scores),
                'all_accuracies': accuracies,
                'all_f1_scores': f1_scores
            }




        with open(os.path.join(self.results_dir, 'aggregated_results.csv'),'w') as f:
            json.dump(aggregated, f,indent=4)

        return aggregated

    def plot_results(self, aggregated_results):
        """Create plots similar to those in the paper"""
        end = []

        # 正确收集数据
        for system in self.ternary_systems:
            end.append(self.results[system]['accuracy'])

        # 绘图设置
        x = np.arange(len(self.ternary_systems))
        fig, ax = plt.subplots(figsize=(12, 8))
        width = 0.25  # 稍微调整宽度以适应三个条形

        # 绘制并排条形图（去掉bottom参数）

        bar2 = ax.bar(x, end, width, label='MAGPIE+Thermo', color='lightcoral', alpha=0.8)

        # 添加数值标签
        def add_labels(bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)

        add_labels(bar2)

        # 设置坐标轴和标签
        ax.set_xlabel('Ternary Systems', fontsize=12)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_title('F1 Score Comparison Across Different Feature Sets', fontsize=14, fontweight='bold')

        # 正确设置x轴刻度
        ax.set_xticks(x)
        ax.set_xticklabels(self.ternary_systems, rotation=45, ha='right')

        # 添加图例
        ax.legend(loc='upper right')

        # 添加网格线
        ax.grid(axis='y', alpha=0.3)

        # 优化布局
        plt.tight_layout()
        # Accuracy comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Accuracy plot
        means: float = aggregated_results['mean_accuracy']
        stds: float = aggregated_results['std_accuracy']

        bars = ax1.bar([1], means, width=0.4, yerr=stds, capsize=5, alpha=0.7)
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Average Prediction Accuracy by Feature Set')
        ax1.grid(True, alpha=0.3)

        # Add value labels on bars
        for bar, mean in zip(bars, [means]):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{mean:.3f}', ha='center', va='bottom')

        # F1-score plot
        means_f1 = aggregated_results['mean_f1']
        stds_f1 = aggregated_results['std_f1']

        bars = ax2.bar([1], means_f1, yerr=stds_f1, capsize=5, alpha=0.7)
        ax2.set_ylabel('F1 Score')
        ax2.set_title('Average F1 Score by Feature Set')
        ax2.grid(True, alpha=0.3)
        # Add value labels on bars —— 修复处：将 zip([bars], [means_f1]) 改为 zip(bars, [means_f1])
        for bar, mean in zip(bars, [means_f1]):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{mean:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'performance_comparison.png'), dpi=300)
        plt.close()

        # Individual system performance
        fig, ax = plt.subplots(figsize=(12, 8))

        x = np.arange(len(self.ternary_systems))
        width = 0.25

        accuracies = []
        for system in self.ternary_systems:
            accuracies.append(self.results[system]['accuracy'])

        ax.bar(x, accuracies, width, label='end')

        ax.set_xlabel('Ternary System')
        ax.set_ylabel('Accuracy')
        ax.set_title('Prediction Accuracy for Individual Ternary Systems')
        ax.set_xticks(x + width)
        ax.set_xticklabels([sys.replace('-', '\n') for sys in self.ternary_systems])
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'individual_system_performance.png'), dpi=300)
        plt.close()
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("Starting phase diagram prediction analysis...")

        # Load and prepare data
        data = self.load_data()
        self.prepare_feature_sets()
        # Perform nested cross-validation
        print("\nPerforming nested cross-validation...")
        results = self.nested_cross_validation(data)

        # Aggregate results
        print("\nAggregating results...")
        aggregated_results = self.aggregate_results()

        # Create plots
        print("Creating visualizations...")
        self.plot_results(aggregated_results)
        # Print summary
        print("\n=== ANALYSIS COMPLETE ===")
        print("Results saved in 'results' directory")
        print("\nSummary of results:")
        print(f"The result:")
        print(
            f"  Mean Accuracy: {aggregated_results['mean_accuracy']:.3f} ± {aggregated_results['std_accuracy']:.3f}")
        print(f"  Mean F1-score: {aggregated_results['mean_f1']:.3f} ± {aggregated_results['std_f1']:.3f}")


def main(devmode = False):
    """Main function to run the phase diagram prediction"""
    predictor = PhaseDiagramPredictor(dev_mode=devmode)
    predictor.run_complete_analysis()



if __name__ == "__main__":
    dev_mode = False
    main(devmode=dev_mode)