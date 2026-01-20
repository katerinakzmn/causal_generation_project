
import numpy as np
import pandas as pd

from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer

from pgmpy.estimators import HillClimbSearch, BIC, MaximumLikelihoodEstimator
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.sampling import BayesianModelSampling
from pgmpy.factors.discrete import TabularCPD



def prepare_for_generative_models(df):
    df_prep = df.copy()

    for col in df_prep.columns:
        # Обработка категориальных переменных
        if df_prep[col].dtype == 'object' or df_prep[col].dtype.name == 'category':
            # Простое кодирование категорий
            try:
                df_prep[col] = pd.Categorical(df_prep[col]).codes
                # Заменяем -1 (пропущенные) на 0
                df_prep[col] = df_prep[col].replace(-1, 0)
            except:
                df_prep[col] = df_prep[col].astype('category').cat.codes

        # Обработка булевых значений
        elif df_prep[col].dtype == 'bool':
            df_prep[col] = df_prep[col].astype(int)

        # Обработка пропущенных значений
        if df_prep[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df_prep[col]):
                df_prep[col] = df_prep[col].fillna(df_prep[col].median())
            else:
                df_prep[col] = df_prep[col].fillna(0)

    return df_prep


class GenerativeModelTrainer:
    def __init__(self, verbose=True):
        self.verbose = verbose

        # Оптимизированные гиперпараметры
        self.ctgan_params = {
            'generator_n_layers_hidden': 2,
            'generator_n_units_hidden': 224,
            'discriminator_n_layers_hidden': 2,
            'discriminator_n_units_hidden': 256,
            'embedding_dim': 128,
            'epochs': 250,
            'pac': 1,
            'discriminator_steps': 1,
            'batch_size': 256
        }

        self.tvae_params = {
            'encoder_n_layers_hidden': 1,
            'encoder_n_units_hidden': 256,
            'decoder_n_layers_hidden': 2,
            'decoder_n_units_hidden': 128,
            'embedding_dim': 40,
            'epochs': 250,
            'batch_size': 256,
            'loss_factor': 2.5
        }

    def prepare_for_sdv(self, df):
        """Подготовка данных для SDV."""
        df_prep = df.copy()
        for col in df_prep.columns:
            if df_prep[col].dtype == bool:
                df_prep[col] = df_prep[col].astype(int)
            elif df_prep[col].dtype == object:
                df_prep[col] = df_prep[col].astype(str)
        return df_prep

    def train_ctgan(self, df_real, n_samples=None):
        """Обучает CTGAN."""
        if n_samples is None:
            n_samples = len(df_real)

        try:
            if self.verbose:
                print(f"  CTGAN: обучаю...")

            df_prep = self.prepare_for_sdv(df_real)
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(df_prep)

            model = CTGANSynthesizer(
                metadata=metadata,
                epochs=self.ctgan_params['epochs'],
                batch_size=self.ctgan_params['batch_size'],
                embedding_dim=self.ctgan_params['embedding_dim'],
                generator_dim=[self.ctgan_params['generator_n_units_hidden']] *
                              self.ctgan_params['generator_n_layers_hidden'],
                discriminator_dim=[self.ctgan_params['discriminator_n_units_hidden']] *
                                  self.ctgan_params['discriminator_n_layers_hidden'],
                pac=self.ctgan_params['pac'],
                discriminator_steps=self.ctgan_params['discriminator_steps'],
                verbose=False
            )

            model.fit(df_prep)
            df_synth = model.sample(num_rows=n_samples)

            # Проверка и коррекция колонок
            self._validate_synthetic_data(df_real, df_synth, "CTGAN")

            if self.verbose:
                print(f"  CTGAN: сгенерировано {len(df_synth)} строк")

            return df_synth

        except Exception as e:
            if self.verbose:
                print(f"  CTGAN ошибка: {str(e)[:100]}")
            return None

    def train_tvae(self, df_real, n_samples=None):
        """Обучает TVAE."""
        if n_samples is None:
            n_samples = len(df_real)

        try:
            if self.verbose:
                print(f"  TVAE: обучаю...")

            df_prep = self.prepare_for_sdv(df_real)
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(df_prep)

            compress_dims = [self.tvae_params['encoder_n_units_hidden']] * \
                            self.tvae_params['encoder_n_layers_hidden']
            decompress_dims = [self.tvae_params['decoder_n_units_hidden']] * \
                              self.tvae_params['decoder_n_layers_hidden']

            model = TVAESynthesizer(
                metadata=metadata,
                epochs=self.tvae_params['epochs'],
                batch_size=self.tvae_params['batch_size'],
                embedding_dim=self.tvae_params['embedding_dim'],
                compress_dims=compress_dims,
                decompress_dims=decompress_dims,
                loss_factor=self.tvae_params['loss_factor'],
                verbose=False
            )

            model.fit(df_prep)
            df_synth = model.sample(num_rows=n_samples)

            # Проверка и коррекция колонок
            self._validate_synthetic_data(df_real, df_synth, "TVAE")

            if self.verbose:
                print(f"  TVAE: сгенерировано {len(df_synth)} строк")

            return df_synth

        except Exception as e:
            if self.verbose:
                print(f"  TVAE ошибка: {str(e)[:100]}")
            return None

    def train_bn(self, df_real, n_samples=None):
        """Обучает Bayesian Network."""
        if n_samples is None:
            n_samples = len(df_real)

        try:
            print(f"  BN: подготавливаю данные...")

            # Подготавливаем данные
            df_prepared = prepare_for_generative_models(df_real)

            # Проверка достаточности данных
            if len(df_prepared) < 20:
                print(f"  BN: недостаточно данных ({len(df_prepared)} строк)")
                return None

            # Обучение структуры
            if self.verbose:
                print(f"  BN: обучение структуры...")

            try:
                hc = HillClimbSearch(df_prepared)
                bic = BIC(df_prepared)
                best_model = hc.estimate(scoring_method=bic, max_indegree=2, max_iter=50)
            except:
                # Fallback: пустая структура
                best_model = DiscreteBayesianNetwork()
                best_model.add_nodes_from(df_prepared.columns)

            # Создание и обучение BN
            bn = DiscreteBayesianNetwork(best_model.edges())

            # Добавление отсутствующих узлов
            all_nodes = list(df_prepared.columns)
            missing_nodes = set(all_nodes) - set(bn.nodes())
            if missing_nodes:
                bn.add_nodes_from(missing_nodes)

            # Обучение параметров
            if self.verbose:
                print(f"  BN: обучение параметров...")

            try:
                bn.fit(df_prepared, estimator=MaximumLikelihoodEstimator)
            except:
                # Простые CPD как fallback
                for node in bn.nodes():
                    unique_vals = df_prepared[node].unique()
                    if len(unique_vals) > 0:
                        probs = [1.0 / len(unique_vals)] * len(unique_vals)
                        bn.add_cpds(TabularCPD(
                            variable=node,
                            variable_card=len(unique_vals),
                            values=[probs]
                        ))

            # Генерация синтетических данных
            if self.verbose:
                print(f"  BN: генерация данных...")

            sampler = BayesianModelSampling(bn)
            df_synth = sampler.forward_sample(size=n_samples, seed=42)

            # Выравнивание колонок
            df_synth = df_synth.reindex(columns=all_nodes)
            for col in all_nodes:
                if col not in df_synth.columns or df_synth[col].isnull().any():
                    if col in df_prepared.columns and len(df_prepared[col].unique()) > 0:
                        df_synth[col] = np.random.choice(df_prepared[col].unique(), size=n_samples)
                    else:
                        df_synth[col] = 0

            if self.verbose:
                print(f"  BN: сгенерировано {len(df_synth)} строк")

            return df_synth

        except Exception as e:
            if self.verbose:
                print(f"  BN ошибка: {str(e)[:100]}")
            return None

    def _validate_synthetic_data(self, df_real, df_synth, model_name):
        """Проверяет и корректирует синтетические данные."""
        # Проверка наличия всех колонок
        missing_cols = set(df_real.columns) - set(df_synth.columns)
        if missing_cols:
            print(f"    {model_name}: добавлены колонки {missing_cols}")
            for col in missing_cols:
                if len(df_real[col].unique()) > 0:
                    df_synth[col] = np.random.choice(df_real[col].unique(), size=len(df_synth))
                else:
                    df_synth[col] = 0

        # Проверка типов данных
        for col in df_real.columns:
            if col in df_synth.columns:
                if df_real[col].dtype != df_synth[col].dtype:
                    try:
                        df_synth[col] = df_synth[col].astype(df_real[col].dtype)
                    except:
                        pass



