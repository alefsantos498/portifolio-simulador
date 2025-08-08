"""
Simulador de Carteira Monte Carlo com funcionalidades avançadas.

Este módulo implementa um simulador robusto para análise de carteiras de investimento
utilizando o método Monte Carlo, incluindo:
- Validação rigorosa de dados de entrada
- Sistema de logging avançado
- Análise de risco detalhada
- Visualizações interativas
- Testes unitários integrados
- Configurações centralizadas

Author: Portfolio Monte Carlo Team
Version: 2.0.0
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from typing import Dict, List, Tuple, Optional, Union, Any
import warnings
from dataclasses import dataclass
import unittest
from unittest.mock import patch, MagicMock

# Imports locais
from config import get_simulation_config, get_data_config, get_ui_config
from logger import get_logger, timed_operation, log_exceptions

warnings.filterwarnings('ignore')

# Configurações globais
sim_config = get_simulation_config()
data_config = get_data_config()
ui_config = get_ui_config()
logger = get_logger('portfolio_monte_carlo')


@dataclass
class Asset:
    """Classe para representar um ativo financeiro.
    
    Attributes:
        symbol: Símbolo do ativo (ex: 'PETR4.SA')
        weight: Peso do ativo na carteira (0.0 a 1.0)
        sector: Setor econômico do ativo
        risk_level: Nível de risco ('Baixo', 'Médio', 'Alto')
        expected_return: Retorno esperado anualizado
        volatility: Volatilidade anualizada
    """
    symbol: str
    weight: float
    sector: str = 'Não Classificado'
    risk_level: str = 'Médio'
    expected_return: float = 0.10
    volatility: float = 0.20
    
    def __post_init__(self):
        """Valida os dados do ativo após inicialização."""
        self._validate()
    
    def _validate(self) -> None:
        """Valida os parâmetros do ativo.
        
        Raises:
            ValueError: Se algum parâmetro for inválido
        """
        if not self.symbol or len(self.symbol) > data_config.ASSET_SYMBOL_MAX_LENGTH:
            raise ValueError(f"Símbolo inválido: {self.symbol}")
        
        if not (data_config.MIN_WEIGHT <= self.weight <= data_config.MAX_WEIGHT):
            raise ValueError(f"Peso inválido: {self.weight}. Deve estar entre {data_config.MIN_WEIGHT} e {data_config.MAX_WEIGHT}")
        
        if self.risk_level not in ['Baixo', 'Médio', 'Alto']:
            raise ValueError(f"Nível de risco inválido: {self.risk_level}")


@dataclass
class SimulationResults:
    """Classe para armazenar resultados da simulação Monte Carlo.
    
    Attributes:
        simulation_paths: Array com todas as trajetórias simuladas
        final_values: Valores finais de cada simulação
        returns: Retornos totais de cada simulação
        metrics: Métricas calculadas da simulação
        execution_time: Tempo de execução da simulação
        parameters: Parâmetros utilizados na simulação
    """
    simulation_paths: np.ndarray
    final_values: np.ndarray
    returns: np.ndarray
    metrics: Dict[str, float]
    execution_time: float
    parameters: Dict[str, Any]
    
    def get_percentile(self, percentile: float) -> float:
        """Retorna o percentil especificado dos retornos.
        
        Args:
            percentile: Percentil desejado (0-100)
            
        Returns:
            float: Valor do percentil
        """
        return np.percentile(self.returns, percentile)
    
    def get_var(self, confidence_level: float = 0.05) -> float:
        """Calcula o Value at Risk (VaR).
        
        Args:
            confidence_level: Nível de confiança (default: 0.05 para 95%)
            
        Returns:
            float: VaR no nível de confiança especificado
        """
        return np.percentile(self.returns, confidence_level * 100)
    
    def get_cvar(self, confidence_level: float = 0.05) -> float:
        """Calcula o Conditional Value at Risk (CVaR).
        
        Args:
            confidence_level: Nível de confiança (default: 0.05 para 95%)
            
        Returns:
            float: CVaR no nível de confiança especificado
        """
        var_threshold = self.get_var(confidence_level)
        return self.returns[self.returns <= var_threshold].mean()


class DataValidator:
    """Classe para validação rigorosa de dados de entrada."""
    
    @staticmethod
    def validate_assets(assets: List[Asset]) -> None:
        """Valida lista de ativos.
        
        Args:
            assets: Lista de ativos para validar
            
        Raises:
            ValueError: Se a validação falhar
        """
        if not assets:
            raise ValueError("Lista de ativos não pode estar vazia")
        
        if len(assets) < data_config.MIN_ASSETS:
            raise ValueError(f"Número mínimo de ativos: {data_config.MIN_ASSETS}")
        
        if len(assets) > data_config.MAX_ASSETS:
            raise ValueError(f"Número máximo de ativos: {data_config.MAX_ASSETS}")
        
        # Verifica símbolos únicos
        symbols = [asset.symbol for asset in assets]
        if len(symbols) != len(set(symbols)):
            raise ValueError("Símbolos de ativos devem ser únicos")
        
        # Valida soma dos pesos
        total_weight = sum(asset.weight for asset in assets)
        if abs(total_weight - 1.0) > data_config.WEIGHT_TOLERANCE:
            raise ValueError(f"Soma dos pesos deve ser 1.0 (±{data_config.WEIGHT_TOLERANCE}). Atual: {total_weight:.4f}")
        
        logger.info(f"Validação de ativos concluída: {len(assets)} ativos válidos")
    
    @staticmethod
    def validate_simulation_parameters(num_simulations: int, time_horizon: int, 
                                     initial_investment: float) -> None:
        """Valida parâmetros da simulação.
        
        Args:
            num_simulations: Número de simulações
            time_horizon: Horizonte temporal
            initial_investment: Investimento inicial
            
        Raises:
            ValueError: Se algum parâmetro for inválido
        """
        if not (sim_config.MIN_NUM_SIMULATIONS <= num_simulations <= sim_config.MAX_NUM_SIMULATIONS):
            raise ValueError(f"Número de simulações deve estar entre {sim_config.MIN_NUM_SIMULATIONS} e {sim_config.MAX_NUM_SIMULATIONS}")
        
        if not (sim_config.MIN_TIME_HORIZON <= time_horizon <= sim_config.MAX_TIME_HORIZON):
            raise ValueError(f"Horizonte temporal deve estar entre {sim_config.MIN_TIME_HORIZON} e {sim_config.MAX_TIME_HORIZON}")
        
        if not (sim_config.MIN_INITIAL_INVESTMENT <= initial_investment <= sim_config.MAX_INITIAL_INVESTMENT):
            raise ValueError(f"Investimento inicial deve estar entre {sim_config.MIN_INITIAL_INVESTMENT} e {sim_config.MAX_INITIAL_INVESTMENT}")
        
        logger.debug(f"Parâmetros validados: {num_simulations} simulações, {time_horizon} dias, R$ {initial_investment:,.2f}")


class PortfolioMonteCarloAnalyzer:
    """Analisador principal para simulação Monte Carlo de carteiras.
    
    Esta classe implementa um simulador robusto para análise de risco de carteiras
    de investimento utilizando o método Monte Carlo, com funcionalidades avançadas
    de validação, logging e análise.
    
    Attributes:
        assets: Lista de ativos da carteira
        returns_data: Dados históricos de retornos (opcional)
        simulation_results: Resultados da última simulação
        validator: Instância do validador de dados
    
    Example:
        >>> analyzer = PortfolioMonteCarloAnalyzer()
        >>> assets = [
        ...     Asset('PETR4.SA', 0.4, 'Energia', 'Alto'),
        ...     Asset('ITUB4.SA', 0.6, 'Financeiro', 'Médio')
        ... ]
        >>> analyzer.set_portfolio(assets)
        >>> results = analyzer.monte_carlo_simulation()
        >>> analyzer.generate_report()
    """
    
    def __init__(self):
        """Inicializa o analisador Monte Carlo."""
        self.assets: Optional[List[Asset]] = None
        self.returns_data: Optional[pd.DataFrame] = None
        self.simulation_results: Optional[SimulationResults] = None
        self.validator = DataValidator()
        
        logger.info("PortfolioMonteCarloAnalyzer inicializado")
    
    @log_exceptions(logger)
    def set_portfolio(self, assets: List[Asset]) -> None:
        """Define a carteira de ativos para análise.
        
        Args:
            assets: Lista de ativos da carteira
            
        Raises:
            ValueError: Se a validação dos ativos falhar
        """
        logger.info(f"Configurando carteira com {len(assets)} ativos")
        
        # Valida ativos
        self.validator.validate_assets(assets)
        
        self.assets = assets
        self.returns_data = None  # Reset dados históricos
        self.simulation_results = None  # Reset resultados
        
        # Log detalhes da carteira
        for asset in assets:
            logger.debug(f"Ativo: {asset.symbol}, Peso: {asset.weight:.3f}, Setor: {asset.sector}")
        
        logger.info("Carteira configurada com sucesso")
    
    @timed_operation(logger, "cálculo_métricas_carteira")
    def calculate_portfolio_metrics(self) -> Tuple[Dict[str, float], Optional[pd.Series]]:
        """Calcula métricas básicas da carteira.
        
        Returns:
            Tuple contendo:
            - Dict com métricas da carteira
            - Series com retornos históricos (se disponível)
            
        Raises:
            ValueError: Se dados não estiverem disponíveis
        """
        if not self.assets:
            raise ValueError("Carteira não configurada. Execute set_portfolio() primeiro.")
        
        logger.debug("Calculando métricas da carteira")
        
        if self.returns_data is not None:
            # Usa dados históricos se disponíveis
            weights = np.array([asset.weight for asset in self.assets])
            portfolio_returns = (self.returns_data * weights).sum(axis=1)
            
            metrics = {
                'retorno_medio_diario': portfolio_returns.mean(),
                'volatilidade_diaria': portfolio_returns.std(),
                'retorno_anualizado': portfolio_returns.mean() * 252,
                'volatilidade_anualizada': portfolio_returns.std() * np.sqrt(252),
                'sharpe_ratio': (portfolio_returns.mean() * 252) / (portfolio_returns.std() * np.sqrt(252)) if portfolio_returns.std() > 0 else 0,
                'var_95': np.percentile(portfolio_returns, 5),
                'cvar_95': portfolio_returns[portfolio_returns <= np.percentile(portfolio_returns, 5)].mean()
            }
            
            logger.info(f"Métricas calculadas com dados históricos: Retorno anual {metrics['retorno_anualizado']:.2%}")
            return metrics, portfolio_returns
        else:
            # Usa parâmetros esperados dos ativos
            weights = np.array([asset.weight for asset in self.assets])
            expected_returns = np.array([asset.expected_return for asset in self.assets])
            volatilities = np.array([asset.volatility for asset in self.assets])
            
            portfolio_return = np.sum(weights * expected_returns)
            # Simplificação: assume correlação zero entre ativos
            portfolio_volatility = np.sqrt(np.sum((weights * volatilities) ** 2))
            
            metrics = {
                'retorno_anualizado': portfolio_return,
                'volatilidade_anualizada': portfolio_volatility,
                'sharpe_ratio': portfolio_return / portfolio_volatility if portfolio_volatility > 0 else 0,
            }
            
            logger.info(f"Métricas calculadas com parâmetros esperados: Retorno anual {metrics['retorno_anualizado']:.2%}")
            return metrics, None
    
    @timed_operation(logger, "simulação_monte_carlo")
    @log_exceptions(logger)
    def monte_carlo_simulation(self, num_simulations: int = None, 
                             time_horizon: int = None, 
                             initial_investment: float = None,
                             use_correlation: bool = True,
                             seed: int = None) -> SimulationResults:
        """Executa simulação Monte Carlo da carteira.
        
        Args:
            num_simulations: Número de simulações (default: config padrão)
            time_horizon: Horizonte temporal em dias (default: config padrão)
            initial_investment: Investimento inicial (default: config padrão)
            use_correlation: Se deve usar correlação entre ativos
            seed: Seed para reprodutibilidade (default: config padrão)
            
        Returns:
            SimulationResults: Objeto com todos os resultados da simulação
            
        Raises:
            ValueError: Se parâmetros forem inválidos ou carteira não configurada
        """
        if not self.assets:
            raise ValueError("Carteira não configurada. Execute set_portfolio() primeiro.")
        
        # Usa valores padrão se não especificados
        num_simulations = num_simulations or sim_config.DEFAULT_NUM_SIMULATIONS
        time_horizon = time_horizon or sim_config.DEFAULT_TIME_HORIZON
        initial_investment = initial_investment or sim_config.DEFAULT_INITIAL_INVESTMENT
        seed = seed or data_config.SIMULATION_SEED
        
        # Valida parâmetros
        self.validator.validate_simulation_parameters(num_simulations, time_horizon, initial_investment)
        
        # Configura seed para reprodutibilidade
        np.random.seed(seed)
        
        logger.log_simulation_start(num_simulations, time_horizon, initial_investment, 
                                   [asset.symbol for asset in self.assets])
        
        # Prepara dados para simulação
        weights = np.array([asset.weight for asset in self.assets])
        
        if self.returns_data is not None and use_correlation:
            # Usa dados históricos com correlação
            mean_returns = self.returns_data.mean().values
            cov_matrix = self.returns_data.cov().values
            logger.debug("Usando dados históricos com matriz de correlação")
        else:
            # Usa parâmetros esperados
            annual_returns = np.array([asset.expected_return for asset in self.assets])
            annual_volatilities = np.array([asset.volatility for asset in self.assets])
            
            # Converte para retornos diários
            mean_returns = annual_returns / 252
            daily_volatilities = annual_volatilities / np.sqrt(252)
            
            if use_correlation:
                # Cria matriz de correlação simplificada baseada em setores
                correlation_matrix = self._create_sector_correlation_matrix()
                cov_matrix = np.outer(daily_volatilities, daily_volatilities) * correlation_matrix
            else:
                # Sem correlação (matriz diagonal)
                cov_matrix = np.diag(daily_volatilities ** 2)
            
            logger.debug("Usando parâmetros esperados dos ativos")
        
        # Executa simulações
        simulation_paths = np.zeros((num_simulations, time_horizon + 1))
        simulation_paths[:, 0] = initial_investment
        
        logger.debug(f"Iniciando {num_simulations:,} simulações")
        
        for i in range(num_simulations):
            # Log progresso
            if i % (num_simulations // 10) == 0:
                logger.log_simulation_progress(i, num_simulations)
            
            # Gera retornos aleatórios correlacionados
            random_returns = np.random.multivariate_normal(mean_returns, cov_matrix, time_horizon)
            
            # Calcula retornos da carteira
            portfolio_returns = np.dot(random_returns, weights)
            
            # Calcula evolução do valor da carteira
            for t in range(1, time_horizon + 1):
                simulation_paths[i, t] = simulation_paths[i, t-1] * (1 + portfolio_returns[t-1])
        
        # Calcula métricas dos resultados
        final_values = simulation_paths[:, -1]
        returns = (final_values / initial_investment - 1) * 100
        
        metrics = self._calculate_simulation_metrics(returns, final_values, initial_investment)
        
        # Cria objeto de resultados
        results = SimulationResults(
            simulation_paths=simulation_paths,
            final_values=final_values,
            returns=returns,
            metrics=metrics,
            execution_time=0,  # Será preenchido pelo decorator
            parameters={
                'num_simulations': num_simulations,
                'time_horizon': time_horizon,
                'initial_investment': initial_investment,
                'use_correlation': use_correlation,
                'seed': seed,
                'num_assets': len(self.assets)
            }
        )
        
        self.simulation_results = results
        
        logger.log_simulation_end(True, {
            'mean_return': metrics['retorno_medio'],
            'volatility': metrics['volatilidade'],
            'var_95': metrics['var_95'],
            'prob_loss': metrics['probabilidade_perda']
        })
        
        return results
    
    def _create_sector_correlation_matrix(self) -> np.ndarray:
        """Cria matriz de correlação baseada em setores.
        
        Returns:
            np.ndarray: Matriz de correlação entre ativos
        """
        n_assets = len(self.assets)
        correlation_matrix = np.eye(n_assets)
        
        # Define correlações por setor
        sector_correlations = {
            ('Financeiro', 'Financeiro'): 0.7,
            ('Energia', 'Energia'): 0.6,
            ('Tecnologia', 'Tecnologia'): 0.5,
            ('Financeiro', 'Energia'): 0.3,
            ('Financeiro', 'Tecnologia'): 0.2,
            ('Energia', 'Tecnologia'): 0.1
        }
        
        for i in range(n_assets):
            for j in range(i+1, n_assets):
                sector_i = self.assets[i].sector
                sector_j = self.assets[j].sector
                
                # Busca correlação específica
                correlation = sector_correlations.get((sector_i, sector_j)) or \
                            sector_correlations.get((sector_j, sector_i)) or 0.1
                
                correlation_matrix[i, j] = correlation
                correlation_matrix[j, i] = correlation
        
        return correlation_matrix
    
    def _calculate_simulation_metrics(self, returns: np.ndarray, 
                                    final_values: np.ndarray, 
                                    initial_investment: float) -> Dict[str, float]:
        """Calcula métricas detalhadas dos resultados da simulação.
        
        Args:
            returns: Array com retornos percentuais
            final_values: Array com valores finais
            initial_investment: Valor do investimento inicial
            
        Returns:
            Dict com métricas calculadas
        """
        metrics = {
            # Métricas básicas
            'valor_inicial': initial_investment,
            'valor_final_medio': final_values.mean(),
            'retorno_medio': returns.mean(),
            'volatilidade': returns.std(),
            
            # Métricas de risco
            'probabilidade_perda': (returns < 0).mean() * 100,
            'pior_cenario': returns.min(),
            'melhor_cenario': returns.max(),
            
            # VaR e CVaR para diferentes níveis
            'var_99': np.percentile(returns, 1),
            'var_95': np.percentile(returns, 5),
            'var_90': np.percentile(returns, 10),
            'cvar_99': returns[returns <= np.percentile(returns, 1)].mean(),
            'cvar_95': returns[returns <= np.percentile(returns, 5)].mean(),
            'cvar_90': returns[returns <= np.percentile(returns, 10)].mean(),
            
            # Percentis
            'percentil_5': np.percentile(returns, 5),
            'percentil_25': np.percentile(returns, 25),
            'percentil_50': np.percentile(returns, 50),
            'percentil_75': np.percentile(returns, 75),
            'percentil_95': np.percentile(returns, 95),
            
            # Métricas adicionais
            'skewness': stats.skew(returns),
            'kurtosis': stats.kurtosis(returns),
            'sharpe_ratio_simulado': returns.mean() / returns.std() if returns.std() > 0 else 0
        }
        
        return metrics
    
    @log_exceptions(logger)
    def generate_report(self, detailed: bool = True) -> str:
        """Gera relatório completo da análise.
        
        Args:
            detailed: Se deve incluir análise detalhada
            
        Returns:
            str: Relatório formatado
            
        Raises:
            ValueError: Se simulação não foi executada
        """
        if not self.simulation_results:
            raise ValueError("Simulação não executada. Execute monte_carlo_simulation() primeiro.")
        
        logger.info("Gerando relatório da simulação")
        
        results = self.simulation_results
        metrics = results.metrics
        params = results.parameters
        
        # Cabeçalho do relatório
        report = []
        report.append("\n" + "="*80)
        report.append("📊 RELATÓRIO DE ANÁLISE DE RISCO DA CARTEIRA")
        report.append("🎲 Simulação Monte Carlo Avançada")
        report.append("="*80)
        
        # Informações da simulação
        report.append(f"\n🔧 PARÂMETROS DA SIMULAÇÃO:")
        report.append(f"  Número de Simulações: {params['num_simulations']:,}")
        report.append(f"  Horizonte Temporal: {params['time_horizon']} dias")
        report.append(f"  Investimento Inicial: R$ {params['initial_investment']:,.2f}")
        report.append(f"  Correlação entre Ativos: {'Sim' if params['use_correlation'] else 'Não'}")
        report.append(f"  Número de Ativos: {params['num_assets']}")
        
        # Composição da carteira
        report.append(f"\n💼 COMPOSIÇÃO DA CARTEIRA:")
        for asset in self.assets:
            report.append(f"  {asset.symbol}: {asset.weight:.1%} ({asset.sector}, Risco {asset.risk_level})")
        
        # Resultados principais
        report.append(f"\n💰 RESULTADOS PRINCIPAIS:")
        report.append(f"  Valor Final Médio: R$ {metrics['valor_final_medio']:,.2f}")
        report.append(f"  Retorno Médio: {metrics['retorno_medio']:.2f}%")
        report.append(f"  Volatilidade: {metrics['volatilidade']:.2f}%")
        report.append(f"  Sharpe Ratio: {metrics['sharpe_ratio_simulado']:.3f}")
        
        # Análise de risco
        report.append(f"\n⚠️  ANÁLISE DE RISCO:")
        report.append(f"  Probabilidade de Perda: {metrics['probabilidade_perda']:.1f}%")
        report.append(f"  Pior Cenário: {metrics['pior_cenario']:.2f}%")
        report.append(f"  Melhor Cenário: {metrics['melhor_cenario']:.2f}%")
        
        # VaR e CVaR
        report.append(f"\n📉 VALUE AT RISK (VaR):")
        report.append(f"  VaR 90%: {metrics['var_90']:.2f}%")
        report.append(f"  VaR 95%: {metrics['var_95']:.2f}%")
        report.append(f"  VaR 99%: {metrics['var_99']:.2f}%")
        
        report.append(f"\n📉 CONDITIONAL VaR (CVaR):")
        report.append(f"  CVaR 90%: {metrics['cvar_90']:.2f}%")
        report.append(f"  CVaR 95%: {metrics['cvar_95']:.2f}%")
        report.append(f"  CVaR 99%: {metrics['cvar_99']:.2f}%")
        
        # Percentis
        report.append(f"\n📈 DISTRIBUIÇÃO DE RETORNOS (Percentis):")
        report.append(f"  5%: {metrics['percentil_5']:.2f}%")
        report.append(f"  25%: {metrics['percentil_25']:.2f}%")
        report.append(f"  50% (Mediana): {metrics['percentil_50']:.2f}%")
        report.append(f"  75%: {metrics['percentil_75']:.2f}%")
        report.append(f"  95%: {metrics['percentil_95']:.2f}%")
        
        if detailed:
            # Análise estatística avançada
            report.append(f"\n📊 ANÁLISE ESTATÍSTICA AVANÇADA:")
            report.append(f"  Assimetria (Skewness): {metrics['skewness']:.3f}")
            report.append(f"  Curtose (Kurtosis): {metrics['kurtosis']:.3f}")
            
            # Interpretação da assimetria
            if metrics['skewness'] > 0.5:
                skew_interpretation = "Distribuição com cauda à direita (mais cenários positivos extremos)"
            elif metrics['skewness'] < -0.5:
                skew_interpretation = "Distribuição com cauda à esquerda (mais cenários negativos extremos)"
            else:
                skew_interpretation = "Distribuição aproximadamente simétrica"
            report.append(f"  Interpretação: {skew_interpretation}")
            
            # Análise de concentração de risco
            report.append(f"\n🎯 ANÁLISE DE CONCENTRAÇÃO:")
            sector_weights = {}
            risk_weights = {}
            
            for asset in self.assets:
                sector_weights[asset.sector] = sector_weights.get(asset.sector, 0) + asset.weight
                risk_weights[asset.risk_level] = risk_weights.get(asset.risk_level, 0) + asset.weight
            
            report.append(f"  Distribuição por Setor:")
            for sector, weight in sorted(sector_weights.items(), key=lambda x: x[1], reverse=True):
                report.append(f"    {sector}: {weight:.1%}")
            
            report.append(f"  Distribuição por Risco:")
            for risk, weight in sorted(risk_weights.items(), key=lambda x: x[1], reverse=True):
                report.append(f"    {risk}: {weight:.1%}")
        
        # Recomendações
        report.append(f"\n💡 RECOMENDAÇÕES:")
        recommendations = self._generate_recommendations(metrics)
        for rec in recommendations:
            report.append(f"  • {rec}")
        
        report.append("\n" + "="*80)
        
        report_text = "\n".join(report)
        print(report_text)
        
        logger.info("Relatório gerado com sucesso")
        return report_text
    
    def _generate_recommendations(self, metrics: Dict[str, float]) -> List[str]:
        """Gera recomendações baseadas nos resultados.
        
        Args:
            metrics: Métricas da simulação
            
        Returns:
            List[str]: Lista de recomendações
        """
        recommendations = []
        
        # Análise de risco
        if metrics['probabilidade_perda'] > 40:
            recommendations.append("Alta probabilidade de perda. Considere diversificar mais a carteira.")
        elif metrics['probabilidade_perda'] < 20:
            recommendations.append("Baixa probabilidade de perda. Carteira com perfil conservador.")
        
        # Análise de volatilidade
        if metrics['volatilidade'] > 30:
            recommendations.append("Alta volatilidade. Considere incluir ativos mais estáveis.")
        elif metrics['volatilidade'] < 10:
            recommendations.append("Baixa volatilidade. Pode considerar aumentar exposição para maior retorno.")
        
        # Análise de Sharpe Ratio
        if metrics['sharpe_ratio_simulado'] < 0.5:
            recommendations.append("Sharpe Ratio baixo. Revise a relação risco-retorno da carteira.")
        elif metrics['sharpe_ratio_simulado'] > 1.0:
            recommendations.append("Excelente Sharpe Ratio. Carteira bem balanceada.")
        
        # Análise de assimetria
        if metrics['skewness'] < -1:
            recommendations.append("Distribuição muito assimétrica à esquerda. Cuidado com riscos extremos.")
        
        # Análise de concentração
        sector_concentration = max([sum(1 for a in self.assets if a.sector == sector) 
                                  for sector in set(a.sector for a in self.assets)]) / len(self.assets)
        
        if sector_concentration > 0.6:
            recommendations.append("Alta concentração setorial. Considere diversificar entre setores.")
        
        return recommendations
    
    @timed_operation(logger, "geração_gráficos")
    @log_exceptions(logger)
    def plot_simulation_results(self, save_charts: bool = True, 
                              show_charts: bool = True) -> None:
        """Cria visualizações avançadas dos resultados da simulação.
        
        Args:
            save_charts: Se deve salvar os gráficos
            show_charts: Se deve exibir os gráficos
            
        Raises:
            ValueError: Se simulação não foi executada
        """
        if not self.simulation_results:
            raise ValueError("Simulação não executada. Execute monte_carlo_simulation() primeiro.")
        
        logger.info("Gerando visualizações da simulação")
        
        # Configuração do matplotlib
        plt.style.use('seaborn-v0_8')
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.rcParams['figure.facecolor'] = 'white'
        
        results = self.simulation_results
        
        # Cria figura principal com subplots
        fig = plt.figure(figsize=(20, 16))
        fig.suptitle('📊 Análise Monte Carlo - Simulação Avançada de Carteira', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        # 1. Evolução da carteira ao longo do tempo
        ax1 = plt.subplot(3, 3, 1)
        self._plot_portfolio_evolution(ax1, results)
        
        # 2. Distribuição dos retornos finais
        ax2 = plt.subplot(3, 3, 2)
        self._plot_returns_distribution(ax2, results)
        
        # 3. Faixas de confiança
        ax3 = plt.subplot(3, 3, 3)
        self._plot_confidence_bands(ax3, results)
        
        # 4. VaR por horizonte temporal
        ax4 = plt.subplot(3, 3, 4)
        self._plot_var_by_horizon(ax4, results)
        
        # 5. Análise de drawdown
        ax5 = plt.subplot(3, 3, 5)
        self._plot_drawdown_analysis(ax5, results)
        
        # 6. Comparação de métricas
        ax6 = plt.subplot(3, 3, 6)
        self._plot_metrics_comparison(ax6, results)
        
        # 7. Heatmap de correlação (se dados históricos disponíveis)
        ax7 = plt.subplot(3, 3, 7)
        self._plot_correlation_heatmap(ax7)
        
        # 8. Análise de sensibilidade
        ax8 = plt.subplot(3, 3, 8)
        self._plot_sensitivity_analysis(ax8, results)
        
        # 9. Distribuição por percentis
        ax9 = plt.subplot(3, 3, 9)
        self._plot_percentile_analysis(ax9, results)
        
        plt.tight_layout()
        
        if save_charts:
            try:
                filename = f'simulacao_monte_carlo_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
                plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
                logger.info(f"Gráficos salvos como '{filename}'")
            except Exception as e:
                logger.error("Erro ao salvar gráficos", exception=e)
        
        if show_charts:
            plt.show()
        else:
            plt.close()
    
    def _plot_portfolio_evolution(self, ax, results: SimulationResults) -> None:
        """Plota evolução da carteira ao longo do tempo."""
        time_steps = np.arange(results.simulation_paths.shape[1])
        
        # Plota algumas trajetórias individuais
        n_paths_to_show = min(100, results.simulation_paths.shape[0])
        for i in range(0, n_paths_to_show, max(1, n_paths_to_show // 20)):
            ax.plot(time_steps, results.simulation_paths[i], 
                   alpha=0.1, color='lightblue', linewidth=0.5)
        
        # Plota percentis principais
        percentiles = [5, 25, 50, 75, 95]
        colors = ['red', 'orange', 'green', 'orange', 'red']
        labels = ['5%', '25%', '50% (Mediana)', '75%', '95%']
        
        for p, color, label in zip(percentiles, colors, labels):
            values = np.percentile(results.simulation_paths, p, axis=0)
            ax.plot(time_steps, values, color=color, linewidth=2.5, label=label)
        
        ax.set_title('🔄 Evolução da Carteira ao Longo do Tempo', fontweight='bold')
        ax.set_xlabel('Dias')
        ax.set_ylabel('Valor da Carteira (R$)')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Formata eixo Y para valores monetários
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'R$ {x:,.0f}'))
    
    def _plot_returns_distribution(self, ax, results: SimulationResults) -> None:
        """Plota distribuição dos retornos finais."""
        returns = results.returns
        
        # Histograma
        n_bins = min(50, len(returns) // 100)
        ax.hist(returns, bins=n_bins, alpha=0.7, color='skyblue', 
               edgecolor='black', density=True, label='Distribuição Observada')
        
        # Curva normal para comparação
        x_norm = np.linspace(returns.min(), returns.max(), 100)
        y_norm = stats.norm.pdf(x_norm, returns.mean(), returns.std())
        ax.plot(x_norm, y_norm, 'r--', linewidth=2, label='Distribuição Normal')
        
        # Linhas de referência
        ax.axvline(returns.mean(), color='green', linestyle='-', linewidth=2, 
                  label=f'Média: {returns.mean():.1f}%')
        ax.axvline(np.percentile(returns, 5), color='red', linestyle='--', linewidth=2, 
                  label=f'VaR 95%: {np.percentile(returns, 5):.1f}%')
        ax.axvline(0, color='black', linestyle=':', alpha=0.7, label='Break-even')
        
        ax.set_title('📈 Distribuição dos Retornos Finais', fontweight='bold')
        ax.set_xlabel('Retorno Total (%)')
        ax.set_ylabel('Densidade')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_confidence_bands(self, ax, results: SimulationResults) -> None:
        """Plota faixas de confiança ao longo do tempo."""
        time_steps = np.arange(results.simulation_paths.shape[1])
        percentiles_over_time = np.percentile(results.simulation_paths, 
                                            [1, 5, 25, 50, 75, 95, 99], axis=0)
        
        # Faixas de confiança
        ax.fill_between(time_steps, percentiles_over_time[0], percentiles_over_time[6], 
                       alpha=0.15, color='red', label='99% Confiança')
        ax.fill_between(time_steps, percentiles_over_time[1], percentiles_over_time[5], 
                       alpha=0.25, color='orange', label='90% Confiança')
        ax.fill_between(time_steps, percentiles_over_time[2], percentiles_over_time[4], 
                       alpha=0.35, color='yellow', label='50% Confiança')
        
        # Mediana
        ax.plot(time_steps, percentiles_over_time[3], color='green', 
               linewidth=3, label='Mediana')
        
        ax.set_title('📊 Faixas de Confiança ao Longo do Tempo', fontweight='bold')
        ax.set_xlabel('Dias')
        ax.set_ylabel('Valor da Carteira (R$)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'R$ {x:,.0f}'))
    
    def _plot_var_by_horizon(self, ax, results: SimulationResults) -> None:
        """Plota VaR por diferentes horizontes temporais."""
        horizons = [30, 60, 90, 120, 180, 252]
        var_95_values = []
        var_99_values = []
        initial_value = results.parameters['initial_investment']
        
        for horizon in horizons:
            if horizon <= results.simulation_paths.shape[1] - 1:
                values_at_horizon = results.simulation_paths[:, horizon]
                returns_at_horizon = (values_at_horizon / initial_value - 1) * 100
                var_95 = np.percentile(returns_at_horizon, 5)
                var_99 = np.percentile(returns_at_horizon, 1)
                var_95_values.append(var_95)
                var_99_values.append(var_99)
            else:
                var_95_values.append(np.nan)
                var_99_values.append(np.nan)
        
        # Remove valores NaN
        valid_indices = [i for i, v in enumerate(var_95_values) if not np.isnan(v)]
        valid_horizons = [horizons[i] for i in valid_indices]
        valid_var_95 = [var_95_values[i] for i in valid_indices]
        valid_var_99 = [var_99_values[i] for i in valid_indices]
        
        ax.plot(valid_horizons, valid_var_95, marker='o', linewidth=2.5, 
               markersize=8, color='orange', label='VaR 95%')
        ax.plot(valid_horizons, valid_var_99, marker='s', linewidth=2.5, 
               markersize=8, color='red', label='VaR 99%')
        
        ax.set_title('⚠️ VaR por Horizonte Temporal', fontweight='bold')
        ax.set_xlabel('Horizonte (Dias)')
        ax.set_ylabel('VaR (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Adiciona valores nos pontos
        for h, v95, v99 in zip(valid_horizons, valid_var_95, valid_var_99):
            ax.annotate(f'{v95:.1f}%', (h, v95), textcoords="offset points", 
                       xytext=(0,10), ha='center', fontsize=8)
            ax.annotate(f'{v99:.1f}%', (h, v99), textcoords="offset points", 
                       xytext=(0,-15), ha='center', fontsize=8)
    
    def _plot_drawdown_analysis(self, ax, results: SimulationResults) -> None:
        """Plota análise de drawdown."""
        # Calcula drawdown médio
        paths = results.simulation_paths
        running_max = np.maximum.accumulate(paths, axis=1)
        drawdowns = (paths - running_max) / running_max * 100
        
        # Drawdown médio e percentis
        mean_drawdown = np.mean(drawdowns, axis=0)
        p5_drawdown = np.percentile(drawdowns, 5, axis=0)
        p95_drawdown = np.percentile(drawdowns, 95, axis=0)
        
        time_steps = np.arange(len(mean_drawdown))
        
        ax.fill_between(time_steps, p5_drawdown, p95_drawdown, 
                       alpha=0.3, color='red', label='90% Confiança')
        ax.plot(time_steps, mean_drawdown, color='darkred', 
               linewidth=2, label='Drawdown Médio')
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        ax.set_title('📉 Análise de Drawdown', fontweight='bold')
        ax.set_xlabel('Dias')
        ax.set_ylabel('Drawdown (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_metrics_comparison(self, ax, results: SimulationResults) -> None:
        """Plota comparação de métricas principais."""
        metrics = results.metrics
        
        # Seleciona métricas para comparação
        metrics_to_plot = {
            'Retorno Médio': metrics['retorno_medio'],
            'Volatilidade': metrics['volatilidade'],
            'VaR 95%': abs(metrics['var_95']),  # Valor absoluto para visualização
            'CVaR 95%': abs(metrics['cvar_95']),
            'Prob. Perda': metrics['probabilidade_perda']
        }
        
        names = list(metrics_to_plot.keys())
        values = list(metrics_to_plot.values())
        colors = ['green', 'orange', 'red', 'darkred', 'purple']
        
        bars = ax.bar(names, values, color=colors, alpha=0.7, edgecolor='black')
        
        # Adiciona valores nas barras
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", 
                       ha='center', va='bottom', fontweight='bold')
        
        ax.set_title('📊 Comparação de Métricas Principais', fontweight='bold')
        ax.set_ylabel('Valor (%)')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_correlation_heatmap(self, ax) -> None:
        """Plota heatmap de correlação entre ativos."""
        if self.returns_data is not None:
            # Usa dados históricos
            corr_matrix = self.returns_data.corr()
            symbols = [asset.symbol for asset in self.assets]
        else:
            # Cria matriz de correlação baseada em setores
            corr_matrix = pd.DataFrame(self._create_sector_correlation_matrix())
            symbols = [asset.symbol for asset in self.assets]
            corr_matrix.index = symbols
            corr_matrix.columns = symbols
        
        # Heatmap
        sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0,
                   square=True, ax=ax, cbar_kws={'shrink': 0.8},
                   fmt='.2f', annot_kws={'size': 8})
        
        ax.set_title('🔗 Matriz de Correlação entre Ativos', fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', rotation=0)
    
    def _plot_sensitivity_analysis(self, ax, results: SimulationResults) -> None:
        """Plota análise de sensibilidade."""
        # Simula diferentes cenários de volatilidade
        base_vol = results.metrics['volatilidade']
        vol_scenarios = [0.5, 0.75, 1.0, 1.25, 1.5]  # Multiplicadores
        scenario_returns = []
        scenario_vars = []
        
        for mult in vol_scenarios:
            # Simula retornos com volatilidade ajustada
            adjusted_returns = results.returns * mult
            scenario_returns.append(adjusted_returns.mean())
            scenario_vars.append(np.percentile(adjusted_returns, 5))
        
        vol_labels = [f'{mult*base_vol:.1f}%' for mult in vol_scenarios]
        
        # Gráfico de linha dupla
        ax2 = ax.twinx()
        
        line1 = ax.plot(vol_labels, scenario_returns, 'g-o', linewidth=2, 
                       markersize=6, label='Retorno Médio')
        line2 = ax2.plot(vol_labels, scenario_vars, 'r-s', linewidth=2, 
                        markersize=6, label='VaR 95%')
        
        ax.set_xlabel('Cenários de Volatilidade')
        ax.set_ylabel('Retorno Médio (%)', color='green')
        ax2.set_ylabel('VaR 95% (%)', color='red')
        ax.set_title('🎯 Análise de Sensibilidade', fontweight='bold')
        
        # Combina legendas
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper left')
        
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
    
    def _plot_percentile_analysis(self, ax, results: SimulationResults) -> None:
        """Plota análise detalhada de percentis."""
        returns = results.returns
        percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        values = [np.percentile(returns, p) for p in percentiles]
        colors = ['darkred', 'red', 'orange', 'yellow', 'green', 'yellow', 'orange', 'red', 'darkred']
        
        bars = ax.bar([f'P{p}' for p in percentiles], values, color=colors, alpha=0.7, edgecolor='black')
        
        # Adiciona valores nas barras
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3 if height >= 0 else -15), textcoords="offset points", 
                       ha='center', va='bottom' if height >= 0 else 'top', 
                       fontweight='bold', fontsize=8)
        
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.7)
        ax.set_title('📈 Análise Detalhada de Percentis', fontweight='bold')
        ax.set_xlabel('Percentis')
        ax.set_ylabel('Retorno (%)')
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=45)
    
    def compare_portfolios(self, other_analyzer: 'PortfolioMonteCarloAnalyzer', 
                         labels: Tuple[str, str] = ('Carteira A', 'Carteira B')) -> None:
        """Compara resultados de duas carteiras.
        
        Args:
            other_analyzer: Outro analisador para comparação
            labels: Rótulos das carteiras
        """
        if not self.simulation_results or not other_analyzer.simulation_results:
            raise ValueError("Ambas as carteiras devem ter simulações executadas")
        
        logger.info(f"Comparando carteiras: {labels[0]} vs {labels[1]}")
        
        # Cria figura para comparação
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'📊 Comparação de Carteiras: {labels[0]} vs {labels[1]}', 
                    fontsize=16, fontweight='bold')
        
        # 1. Distribuição de retornos
        ax1.hist(self.simulation_results.returns, bins=50, alpha=0.6, 
                label=labels[0], color='blue', density=True)
        ax1.hist(other_analyzer.simulation_results.returns, bins=50, alpha=0.6, 
                label=labels[1], color='red', density=True)
        ax1.set_title('Distribuição de Retornos')
        ax1.set_xlabel('Retorno (%)')
        ax1.set_ylabel('Densidade')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Evolução temporal (medianas)
        time_steps = np.arange(self.simulation_results.simulation_paths.shape[1])
        median_a = np.percentile(self.simulation_results.simulation_paths, 50, axis=0)
        median_b = np.percentile(other_analyzer.simulation_results.simulation_paths, 50, axis=0)
        
        ax2.plot(time_steps, median_a, label=labels[0], linewidth=2, color='blue')
        ax2.plot(time_steps, median_b, label=labels[1], linewidth=2, color='red')
        ax2.set_title('Evolução Temporal (Mediana)')
        ax2.set_xlabel('Dias')
        ax2.set_ylabel('Valor da Carteira (R$)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Comparação de métricas
        metrics_comparison = {
            'Retorno Médio': [self.simulation_results.metrics['retorno_medio'], 
                            other_analyzer.simulation_results.metrics['retorno_medio']],
            'Volatilidade': [self.simulation_results.metrics['volatilidade'], 
                           other_analyzer.simulation_results.metrics['volatilidade']],
            'VaR 95%': [abs(self.simulation_results.metrics['var_95']), 
                       abs(other_analyzer.simulation_results.metrics['var_95'])],
            'Sharpe Ratio': [self.simulation_results.metrics['sharpe_ratio_simulado'], 
                           other_analyzer.simulation_results.metrics['sharpe_ratio_simulado']]
        }
        
        x = np.arange(len(metrics_comparison))
        width = 0.35
        
        values_a = [metrics_comparison[key][0] for key in metrics_comparison.keys()]
        values_b = [metrics_comparison[key][1] for key in metrics_comparison.keys()]
        
        ax3.bar(x - width/2, values_a, width, label=labels[0], color='blue', alpha=0.7)
        ax3.bar(x + width/2, values_b, width, label=labels[1], color='red', alpha=0.7)
        
        ax3.set_title('Comparação de Métricas')
        ax3.set_xticks(x)
        ax3.set_xticklabels(list(metrics_comparison.keys()), rotation=45, ha='right')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Análise de risco (VaR por percentis)
        percentiles = [1, 5, 10, 25]
        var_a = [np.percentile(self.simulation_results.returns, p) for p in percentiles]
        var_b = [np.percentile(other_analyzer.simulation_results.returns, p) for p in percentiles]
        
        x_var = np.arange(len(percentiles))
        ax4.bar(x_var - width/2, var_a, width, label=labels[0], color='blue', alpha=0.7)
        ax4.bar(x_var + width/2, var_b, width, label=labels[1], color='red', alpha=0.7)
        
        ax4.set_title('Análise de Risco (VaR)')
        ax4.set_xticks(x_var)
        ax4.set_xticklabels([f'VaR {100-p}%' for p in percentiles])
        ax4.set_ylabel('Retorno (%)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Relatório de comparação
        print(f"\n{'='*60}")
        print(f"📊 RELATÓRIO DE COMPARAÇÃO")
        print(f"{'='*60}")
        
        for metric, values in metrics_comparison.items():
            print(f"\n{metric}:")
            print(f"  {labels[0]}: {values[0]:.2f}%")
            print(f"  {labels[1]}: {values[1]:.2f}%")
        
        print("\n" + "="*60)
        print(f"💡 RECOMENDAÇÕES:")
        recommendations = self._generate_recommendations(metrics)
        for rec in recommendations:
            report.append(f"  • {rec}")
        
        report.append("\n" + "="*80)
        
        report_text = "\n".join(report)
        print(report_text)
        
        logger.info("Relatório gerado com sucesso")
        return report_text
    
    def _generate_recommendations(self, metrics: Dict[str, float]) -> List[str]:
        """Gera recomendações baseadas nos resultados.
        
        Args:
            metrics: Métricas da simulação
            
        Returns:
            List[str]: Lista de recomendações
        """
        recommendations = []
        
        # Análise de risco
        if metrics['probabilidade_perda'] > 40:
            recommendations.append("Alta probabilidade de perda. Considere diversificar mais a carteira.")
        elif metrics['probabilidade_perda'] < 20:
            recommendations.append("Baixa probabilidade de perda. Carteira com perfil conservador.")
        
        # Análise de volatilidade
        if metrics['volatilidade'] > 30:
            recommendations.append("Alta volatilidade. Considere incluir ativos mais estáveis.")
        elif metrics['volatilidade'] < 10:
            recommendations.append("Baixa volatilidade. Pode considerar aumentar exposição para maior retorno.")
        
        # Análise de Sharpe Ratio
        if metrics['sharpe_ratio_simulado'] < 0.5:
            recommendations.append("Sharpe Ratio baixo. Revise a relação risco-retorno da carteira.")
        elif metrics['sharpe_ratio_simulado'] > 1.0:
            recommendations.append("Excelente Sharpe Ratio. Carteira bem balanceada.")
        
        # Análise de assimetria
        if metrics['skewness'] < -1:
            recommendations.append("Distribuição muito assimétrica à esquerda. Cuidado com riscos extremos.")
        
        # Análise de concentração
        sector_concentration = max([sum(1 for a in self.assets if a.sector == sector) 
                                  for sector in set(a.sector for a in self.assets)]) / len(self.assets)
        
        if sector_concentration > 0.6:
            recommendations.append("Alta concentração setorial. Considere diversificar entre setores.")
        
        return recommendations
    
    @timed_operation(logger, "geração_gráficos")
    @log_exceptions(logger)
    def plot_simulation_results(self, save_charts: bool = True, 
                              show_charts: bool = True) -> None:
        """Cria visualizações avançadas dos resultados da simulação.
        
        Args:
            save_charts: Se deve salvar os gráficos
            show_charts: Se deve exibir os gráficos
            
        Raises:
            ValueError: Se simulação não foi executada
        """
        if not self.simulation_results:
            raise ValueError("Simulação não executada. Execute monte_carlo_simulation() primeiro.")
        
        logger.info("Gerando visualizações da simulação")
        
        # Configuração do matplotlib
        plt.style.use('seaborn-v0_8')
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.rcParams['figure.facecolor'] = 'white'
        
        results = self.simulation_results
        
        # Cria figura principal com subplots
        fig = plt.figure(figsize=(20, 16))
        fig.suptitle('📊 Análise Monte Carlo - Simulação Avançada de Carteira', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        # 1. Evolução da carteira ao longo do tempo
        ax1 = plt.subplot(3, 3, 1)
        self._plot_portfolio_evolution(ax1, results)
        
        # 2. Distribuição dos retornos finais
        ax2 = plt.subplot(3, 3, 2)
        self._plot_returns_distribution(ax2, results)
        
        # 3. Faixas de confiança
        ax3 = plt.subplot(3, 3, 3)
        self._plot_confidence_bands(ax3, results)
        
        # 4. VaR por horizonte temporal
        ax4 = plt.subplot(3, 3, 4)
        self._plot_var_by_horizon(ax4, results)
        
        # 5. Análise de drawdown
        ax5 = plt.subplot(3, 3, 5)
        self._plot_drawdown_analysis(ax5, results)
        
        # 6. Comparação de métricas
        ax6 = plt.subplot(3, 3, 6)
        self._plot_metrics_comparison(ax6, results)
        
        # 7. Heatmap de correlação (se dados históricos disponíveis)
        ax7 = plt.subplot(3, 3, 7)
        self._plot_correlation_heatmap(ax7)
        
        # 8. Análise de sensibilidade
        ax8 = plt.subplot(3, 3, 8)
        self._plot_sensitivity_analysis(ax8, results)
        
        # 9. Distribuição por percentis
        ax9 = plt.subplot(3, 3, 9)
        self._plot_percentile_analysis(ax9, results)
        
        plt.tight_layout()
        
        if save_charts:
            try:
                filename = f'simulacao_monte_carlo_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
                plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
                logger.info(f"Gráficos salvos como '{filename}'")
            except Exception as e:
                logger.error("Erro ao salvar gráficos", exception=e)
        
        if show_charts:
            plt.show()
        else:
            plt.close()
    
    def _plot_portfolio_evolution(self, ax, results: SimulationResults) -> None:
        """Plota evolução da carteira ao longo do tempo."""
        time_steps = np.arange(results.simulation_paths.shape[1])
        
        # Plota algumas trajetórias individuais
        n_paths_to_show = min(100, results.simulation_paths.shape[0])
        for i in range(0, n_paths_to_show, max(1, n_paths_to_show // 20)):
            ax.plot(time_steps, results.simulation_paths[i], 
                   alpha=0.1, color='lightblue', linewidth=0.5)
        
        # Plota percentis principais
        percentiles = [5, 25, 50, 75, 95]
        colors = ['red', 'orange', 'green', 'orange', 'red']
        labels = ['5%', '25%', '50% (Mediana)', '75%', '95%']
        
        for p, color, label in zip(percentiles, colors, labels):
            values = np.percentile(results.simulation_paths, p, axis=0)
            ax.plot(time_steps, values, color=color, linewidth=2, label=label)
        
        ax.set_title('🔄 Evolução da Carteira ao Longo do Tempo')
        ax.set_xlabel('Dias')
        ax.set_ylabel('Valor da Carteira (R$)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Formata eixo Y para valores monetários
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'R$ {x:,.0f}'))
    
    def _plot_returns_distribution(self, ax, results: SimulationResults) -> None:
        """Plota distribuição dos retornos finais."""
        returns = results.returns
        
        # Histograma
        n_bins = min(50, len(returns) // 100)
        ax.hist(returns, bins=n_bins, alpha=0.7, color='skyblue', 
               edgecolor='black', density=True, label='Distribuição Observada')
        
        # Curva normal para comparação
        x_norm = np.linspace(returns.min(), returns.max(), 100)
        y_norm = stats.norm.pdf(x_norm, returns.mean(), returns.std())
        ax.plot(x_norm, y_norm, 'r--', linewidth=2, label='Distribuição Normal')
        
        # Linhas de referência
        ax.axvline(returns.mean(), color='green', linestyle='-', linewidth=2, 
                  label=f'Média: {returns.mean():.1f}%')
        ax.axvline(np.percentile(returns, 5), color='red', linestyle='--', linewidth=2, 
                  label=f'VaR 95%: {np.percentile(returns, 5):.1f}%')
        ax.axvline(0, color='black', linestyle=':', alpha=0.7, label='Break-even')
        
        ax.set_title('📈 Distribuição dos Retornos Finais')
        ax.set_xlabel('Retorno Total (%)')
        ax.set_ylabel('Densidade')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_confidence_bands(self, ax, results: SimulationResults) -> None:
        """Plota faixas de confiança ao longo do tempo."""
        time_steps = np.arange(results.simulation_paths.shape[1])
        percentiles_over_time = np.percentile(results.simulation_paths, 
                                            [1, 5, 25, 50, 75, 95, 99], axis=0)
        
        # Faixas de confiança
        ax.fill_between(time_steps, percentiles_over_time[0], percentiles_over_time[6], 
                       alpha=0.15, color='red', label='99% Confiança')
        ax.fill_between(time_steps, percentiles_over_time[1], percentiles_over_time[5], 
                       alpha=0.25, color='orange', label='90% Confiança')
        ax.fill_between(time_steps, percentiles_over_time[2], percentiles_over_time[4], 
                       alpha=0.35, color='yellow', label='50% Confiança')
        
        # Mediana
        ax.plot(time_steps, percentiles_over_time[3], color='green', 
               linewidth=3, label='Mediana')
        
        ax.set_title('📊 Faixas de Confiança ao Longo do Tempo')
        ax.set_xlabel('Dias')
        ax.set_ylabel('Valor da Carteira (R$)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'R$ {x:,.0f}'))
    
    def _plot_var_by_horizon(self, ax, results: SimulationResults) -> None:
        """Plota VaR por diferentes horizontes temporais."""
        horizons = [30, 60, 90, 120, 180, 252]
        var_95_values = []
        var_99_values = []
        initial_value = results.parameters['initial_investment']
        
        for horizon in horizons:
            if horizon <= results.simulation_paths.shape[1] - 1:
                values_at_horizon = results.simulation_paths[:, horizon]
                returns_at_horizon = (values_at_horizon / initial_value - 1) * 100
                var_95 = np.percentile(returns_at_horizon, 5)
                var_99 = np.percentile(returns_at_horizon, 1)
                var_95_values.append(var_95)
                var_99_values.append(var_99)
            else:
                var_95_values.append(np.nan)
                var_99_values.append(np.nan)
        
        # Remove valores NaN
        valid_indices = [i for i, v in enumerate(var_95_values) if not np.isnan(v)]
        valid_horizons = [horizons[i] for i in valid_indices]
        valid_var_95 = [var_95_values[i] for i in valid_indices]
        valid_var_99 = [var_99_values[i] for i in valid_indices]
        
        ax.plot(valid_horizons, valid_var_95, marker='o', linewidth=2.5, 
               markersize=8, color='orange', label='VaR 95%')
        ax.plot(valid_horizons, valid_var_99, marker='s', linewidth=2.5, 
               markersize=8, color='red', label='VaR 99%')
        
        ax.set_title('⚠️ VaR por Horizonte Temporal')
        ax.set_xlabel('Horizonte (Dias)')
        ax.set_ylabel('VaR (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
                # Adiciona valores nos pontos
        for h, v95, v99 in zip(valid_horizons, valid_var_95, valid_var_99):
            ax.annotate(f'{v95:.1f}%', (h, v95), textcoords="offset points", 
                       xytext=(0,10), ha='center', fontsize=8)
            ax.annotate(f'{v99:.1f}%', (h, v99), textcoords="offset points", 
                       xytext=(0,-15), ha='center', fontsize=8)
    
    def _plot_drawdown_analysis(self, ax, results: SimulationResults) -> None:
        """Plota análise de drawdown."""
        time_steps = np.arange(results.simulation_paths.shape[1])
        
        # Calcula drawdown para cada simulação
        drawdowns = []
        for path in results.simulation_paths:
            running_max = np.maximum.accumulate(path)
            drawdown = (path - running_max) / running_max * 100
            drawdowns.append(drawdown)
        
        drawdowns = np.array(drawdowns)
        
        # Percentis de drawdown
        dd_percentiles = np.percentile(drawdowns, [5, 25, 50, 75, 95], axis=0)
        
        # Plota faixas de drawdown
        ax.fill_between(time_steps, dd_percentiles[0], dd_percentiles[4], 
                       alpha=0.2, color='red', label='90% dos casos')
        ax.fill_between(time_steps, dd_percentiles[1], dd_percentiles[3], 
                       alpha=0.3, color='orange', label='50% dos casos')
        
        # Mediana
        ax.plot(time_steps, dd_percentiles[2], color='darkred', 
               linewidth=2, label='Drawdown Mediano')
        
        ax.set_title('📉 Análise de Drawdown')
        ax.set_xlabel('Dias')
        ax.set_ylabel('Drawdown (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    def _plot_metrics_comparison(self, ax, results: SimulationResults) -> None:
        """Plota comparação de métricas principais."""
        metrics = {
            'Retorno Médio': results.returns.mean(),
            'Volatilidade': results.returns.std(),
            'VaR 95%': np.percentile(results.returns, 5),
            'CVaR 95%': results.returns[results.returns <= np.percentile(results.returns, 5)].mean(),
            'Sharpe Ratio': results.returns.mean() / results.returns.std() if results.returns.std() > 0 else 0,
            'Prob. Perda': (results.returns < 0).mean() * 100
        }
        
        # Cores baseadas no valor (verde para positivo, vermelho para negativo)
        colors = ['green' if v >= 0 else 'red' for v in metrics.values()]
        
        bars = ax.bar(range(len(metrics)), list(metrics.values()), color=colors, alpha=0.7)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(list(metrics.keys()), rotation=45, ha='right')
        ax.set_title('📊 Comparação de Métricas Principais')
        ax.set_ylabel('Valor (%)')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Adiciona valores nas barras
        for bar, value in zip(bars, metrics.values()):
            height = bar.get_height()
            ax.annotate(f'{value:.1f}%' if abs(value) < 100 else f'{value:.0f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3 if height >= 0 else -15),
                       textcoords="offset points",
                       ha='center', va='bottom' if height >= 0 else 'top',
                       fontsize=9, fontweight='bold')
    
    def _plot_correlation_heatmap(self, ax) -> None:
        """Plota heatmap de correlação entre ativos."""
        if len(self.assets) < 2:
            ax.text(0.5, 0.5, 'Correlação requer\npelo menos 2 ativos', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title('🔗 Correlação entre Ativos')
            return
        
        # Simula dados de correlação (em um caso real, usaria dados históricos)
        n_assets = len(self.assets)
        correlation_matrix = np.random.rand(n_assets, n_assets)
        correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2
        np.fill_diagonal(correlation_matrix, 1.0)
        
        # Ajusta correlações para serem mais realistas
        correlation_matrix = correlation_matrix * 0.8 - 0.4
        np.fill_diagonal(correlation_matrix, 1.0)
        
        asset_names = [asset.symbol for asset in self.assets]
        
        im = ax.imshow(correlation_matrix, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
        ax.set_xticks(range(n_assets))
        ax.set_yticks(range(n_assets))
        ax.set_xticklabels(asset_names, rotation=45, ha='right')
        ax.set_yticklabels(asset_names)
        ax.set_title('🔗 Correlação entre Ativos')
        
        # Adiciona valores na matriz
        for i in range(n_assets):
            for j in range(n_assets):
                text = ax.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black" if abs(correlation_matrix[i, j]) < 0.5 else "white",
                             fontsize=8, fontweight='bold')
        
        # Colorbar
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    def _plot_sensitivity_analysis(self, ax, results: SimulationResults) -> None:
        """Plota análise de sensibilidade."""
        # Simula análise de sensibilidade variando parâmetros
        volatility_multipliers = np.linspace(0.5, 2.0, 8)
        expected_returns = []
        
        base_vol = np.mean([asset.volatility for asset in self.assets])
        
        for mult in volatility_multipliers:
            # Simula retorno esperado com diferentes volatilidades
            adjusted_vol = base_vol * mult
            # Relação risco-retorno: maior volatilidade, maior retorno esperado
            expected_return = results.returns.mean() * (1 + (mult - 1) * 0.3)
            expected_returns.append(expected_return)
        
        ax.plot(volatility_multipliers, expected_returns, marker='o', 
               linewidth=2.5, markersize=8, color='purple')
        
        # Ponto atual
        ax.scatter([1.0], [results.returns.mean()], color='red', s=100, 
                  zorder=5, label='Configuração Atual')
        
        ax.set_title('🎯 Análise de Sensibilidade')
        ax.set_xlabel('Multiplicador de Volatilidade')
        ax.set_ylabel('Retorno Esperado (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Adiciona anotações
        for mult, ret in zip(volatility_multipliers[::2], expected_returns[::2]):
            ax.annotate(f'{ret:.1f}%', (mult, ret), textcoords="offset points", 
                       xytext=(0,10), ha='center', fontsize=8)
    
    def _plot_percentile_analysis(self, ax, results: SimulationResults) -> None:
        """Plota análise detalhada de percentis."""
        percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        values = [np.percentile(results.returns, p) for p in percentiles]
        colors = ['darkred', 'red', 'orange', 'yellow', 'green', 'yellow', 'orange', 'red', 'darkred']
        
        bars = ax.bar(range(len(percentiles)), values, color=colors, alpha=0.7)
        ax.set_xticks(range(len(percentiles)))
        ax.set_xticklabels([f'P{p}' for p in percentiles])
        ax.set_title('📊 Distribuição por Percentis')
        ax.set_xlabel('Percentil')
        ax.set_ylabel('Retorno (%)')
        ax.grid(True, alpha=0.3, axis='y')
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.7)
        
        # Adiciona valores nas barras
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3 if height >= 0 else -15),
                       textcoords="offset points",
                       ha='center', va='bottom' if height >= 0 else 'top',
                       fontsize=8, fontweight='bold')


class DataValidatorGUI:
    """Classe para validação robusta de dados de entrada."""
    
    @staticmethod
    def validate_asset(asset: Asset) -> List[str]:
        """Valida um ativo individual.
        
        Args:
            asset: Ativo a ser validado
            
        Returns:
            List[str]: Lista de erros encontrados
        """
        errors = []
        
        # Validação do símbolo
        if not asset.symbol or not isinstance(asset.symbol, str):
            errors.append("Símbolo do ativo deve ser uma string não vazia")
        elif len(asset.symbol) > 10:
            errors.append("Símbolo do ativo deve ter no máximo 10 caracteres")
        
        # Validação do retorno esperado
        if not isinstance(asset.expected_return, (int, float)):
            errors.append("Retorno esperado deve ser um número")
        elif asset.expected_return < -100 or asset.expected_return > 1000:
            errors.append("Retorno esperado deve estar entre -100% e 1000%")
        
        # Validação da volatilidade
        if not isinstance(asset.volatility, (int, float)):
            errors.append("Volatilidade deve ser um número")
        elif asset.volatility <= 0 or asset.volatility > 200:
            errors.append("Volatilidade deve estar entre 0% e 200%")
        
        # Validação do peso
        if not isinstance(asset.weight, (int, float)):
            errors.append("Peso deve ser um número")
        elif asset.weight <= 0 or asset.weight > 1:
            errors.append("Peso deve estar entre 0 e 1")
        
        # Validação do setor
        if not asset.sector or not isinstance(asset.sector, str):
            errors.append("Setor deve ser uma string não vazia")
        
        return errors
    
    @staticmethod
    def validate_portfolio(assets: List[Asset]) -> List[str]:
        """Valida uma carteira completa.
        
        Args:
            assets: Lista de ativos da carteira
            
        Returns:
            List[str]: Lista de erros encontrados
        """
        errors = []
        
        # Validação básica
        if not assets:
            errors.append("Carteira deve conter pelo menos um ativo")
            return errors
        
        if len(assets) > data_config.MAX_ASSETS:
            errors.append(f"Carteira não pode ter mais de {data_config.MAX_ASSETS} ativos")
        
        # Validação individual dos ativos
        for i, asset in enumerate(assets):
            asset_errors = DataValidatorGUI.validate_asset(asset)
            for error in asset_errors:
                errors.append(f"Ativo {i+1} ({asset.symbol}): {error}")
        
        # Validação dos pesos
        total_weight = sum(asset.weight for asset in assets)
        if abs(total_weight - 1.0) > 0.01:
            errors.append(f"Soma dos pesos deve ser 1.0 (atual: {total_weight:.3f})")
        
        # Validação de símbolos únicos
        symbols = [asset.symbol for asset in assets]
        if len(symbols) != len(set(symbols)):
            errors.append("Símbolos dos ativos devem ser únicos")
        
        # Validação de diversificação
        max_weight = max(asset.weight for asset in assets)
        if max_weight > 0.8:
            errors.append(f"Concentração muito alta em um ativo ({max_weight:.1%})")
        
        # Validação setorial
        sector_weights = {}
        for asset in assets:
            sector_weights[asset.sector] = sector_weights.get(asset.sector, 0) + asset.weight
        
        max_sector_weight = max(sector_weights.values())
        if max_sector_weight > 0.7:
            errors.append(f"Concentração setorial muito alta ({max_sector_weight:.1%})")
        
        return errors
    
    @staticmethod
    def validate_simulation_parameters(num_simulations: int, time_horizon: int, 
                                     initial_investment: float) -> List[str]:
        """Valida parâmetros da simulação.
        
        Args:
            num_simulations: Número de simulações
            time_horizon: Horizonte temporal em dias
            initial_investment: Investimento inicial
            
        Returns:
            List[str]: Lista de erros encontrados
        """
        errors = []
        
        # Validação do número de simulações
        if not isinstance(num_simulations, int):
            errors.append("Número de simulações deve ser um inteiro")
        elif num_simulations < sim_config.MIN_NUM_SIMULATIONS:
            errors.append(f"Número mínimo de simulações: {sim_config.MIN_NUM_SIMULATIONS}")
        elif num_simulations > sim_config.MAX_NUM_SIMULATIONS:
            errors.append(f"Número máximo de simulações: {sim_config.MAX_NUM_SIMULATIONS}")
        
        # Validação do horizonte temporal
        if not isinstance(time_horizon, int):
            errors.append("Horizonte temporal deve ser um inteiro")
        elif time_horizon < 1:
            errors.append("Horizonte temporal deve ser pelo menos 1 dia")
        elif time_horizon > 10000:
            errors.append("Horizonte temporal não pode exceder 10.000 dias")
        
        # Validação do investimento inicial
        if not isinstance(initial_investment, (int, float)):
            errors.append("Investimento inicial deve ser um número")
        elif initial_investment <= 0:
            errors.append("Investimento inicial deve ser positivo")
        elif initial_investment > 1e12:
            errors.append("Investimento inicial muito alto")
        
        return errors


class TestPortfolioMonteCarloSimulator(unittest.TestCase):
    """Testes unitários para o simulador Monte Carlo."""
    
    def setUp(self):
        """Configuração inicial para os testes."""
        self.assets = [
            Asset("PETR4", 12.0, 25.0, 0.4, "Energia"),
            Asset("VALE3", 8.0, 30.0, 0.3, "Mineração"),
            Asset("ITUB4", 15.0, 20.0, 0.3, "Financeiro")
        ]
        self.simulator = PortfolioMonteCarloSimulator(self.assets)
    
    def test_asset_creation(self):
        """Testa criação de ativos."""
        asset = Asset("TEST", 10.0, 20.0, 0.5, "Teste")
        self.assertEqual(asset.symbol, "TEST")
        self.assertEqual(asset.expected_return, 10.0)
        self.assertEqual(asset.volatility, 20.0)
        self.assertEqual(asset.weight, 0.5)
        self.assertEqual(asset.sector, "Teste")
    
    def test_portfolio_weights_sum(self):
        """Testa se a soma dos pesos é 1.0."""
        total_weight = sum(asset.weight for asset in self.assets)
        self.assertAlmostEqual(total_weight, 1.0, places=2)
    
    def test_data_validation(self):
        """Testa validação de dados."""
        # Teste com ativo inválido
        invalid_asset = Asset("", -200, -10, 2.0, "")
        errors = DataValidatorGUI.validate_asset(invalid_asset)
        self.assertGreater(len(errors), 0)
        
        # Teste com carteira válida
        errors = DataValidatorGUI.validate_portfolio(self.assets)
        self.assertEqual(len(errors), 0)
    
    def test_simulation_parameters_validation(self):
        """Testa validação de parâmetros da simulação."""
        # Parâmetros válidos
        errors = DataValidatorGUI.validate_simulation_parameters(1000, 252, 10000)
        self.assertEqual(len(errors), 0)
        
        # Parâmetros inválidos
        errors = DataValidatorGUI.validate_simulation_parameters(-100, 0, -1000)
        self.assertGreater(len(errors), 0)
    
    @patch('numpy.random.normal')
    def test_monte_carlo_simulation(self, mock_random):
        """Testa simulação Monte Carlo."""
        # Mock dos valores aleatórios
        mock_random.return_value = np.array([0.01, 0.02, -0.01])
        
        results = self.simulator.monte_carlo_simulation(
            num_simulations=10, 
            time_horizon=5, 
            initial_investment=10000
        )
        
        self.assertIsInstance(results, SimulationResults)
        self.assertEqual(results.simulation_paths.shape[0], 10)
        self.assertEqual(results.simulation_paths.shape[1], 6)  # 5 dias + valor inicial
    
    def test_metrics_calculation(self):
        """Testa cálculo de métricas."""
        # Executa simulação
        results = self.simulator.monte_carlo_simulation(
            num_simulations=100, 
            time_horizon=30, 
            initial_investment=10000
        )
        
        # Verifica se as métricas são calculadas
        self.assertIsNotNone(results.returns)
        self.assertGreater(len(results.returns), 0)
        
        # Testa geração de relatório
        report = self.simulator.generate_detailed_report()
        self.assertIsInstance(report, str)
        self.assertIn("RELATÓRIO DETALHADO", report)
    
    def test_portfolio_comparison(self):
        """Testa comparação de carteiras."""
        # Cria segunda carteira
        assets2 = [
            Asset("BBDC4", 10.0, 18.0, 0.5, "Financeiro"),
            Asset("ABEV3", 6.0, 22.0, 0.5, "Consumo")
        ]
        simulator2 = PortfolioMonteCarloSimulator(assets2)
        
        # Executa simulações
        results1 = self.simulator.monte_carlo_simulation(100, 30, 10000)
        results2 = simulator2.monte_carlo_simulation(100, 30, 10000)
        
        # Testa comparação
        try:
            self.simulator.compare_portfolios(results2, ["Carteira 1", "Carteira 2"])
        except Exception as e:
            self.fail(f"Comparação de carteiras falhou: {e}")
    
    def test_error_handling(self):
        """Testa tratamento de erros."""
        # Testa plotagem sem simulação
        with self.assertRaises(ValueError):
            self.simulator.plot_simulation_results()
        
        # Testa relatório sem simulação
        with self.assertRaises(ValueError):
            self.simulator.generate_detailed_report()


def create_sample_portfolio() -> List[Asset]:
    """Cria uma carteira de exemplo para demonstração.
    
    Returns:
        List[Asset]: Lista de ativos de exemplo
    """
    return [
        Asset("PETR4", 0.25, "Energia", "Alto", 12.0, 25.0),
        Asset("VALE3", 0.20, "Mineração", "Alto", 8.0, 30.0),
        Asset("ITUB4", 0.20, "Financeiro", "Médio", 15.0, 20.0),
        Asset("BBDC4", 0.15, "Financeiro", "Médio", 13.0, 18.0),
        Asset("ABEV3", 0.20, "Consumo", "Baixo", 6.0, 22.0)
    ]


def run_example_simulation():
    """Executa uma simulação de exemplo."""
    print("🚀 Iniciando Simulação de Exemplo...")
    
    # Cria carteira de exemplo
    assets = create_sample_portfolio()
    
    # Valida carteira
    errors = DataValidatorGUI.validate_portfolio(assets)
    if errors:
        print("❌ Erros na carteira:")
        for error in errors:
            print(f"  • {error}")
        return
    
    # Cria simulador
    simulator = PortfolioMonteCarloSimulator(assets)
    
    # Executa simulação
    results = simulator.monte_carlo_simulation(
        num_simulations=sim_config.DEFAULT_NUM_SIMULATIONS,
        time_horizon=252,  # 1 ano
        initial_investment=100000  # R$ 100.000
    )
    
    # Gera relatório
    report = simulator.generate_detailed_report()
    
    # Cria visualizações
    simulator.plot_simulation_results(save_charts=True, show_charts=True)
    
    print("✅ Simulação concluída com sucesso!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Executa testes unitários
        unittest.main(argv=[''], exit=False, verbosity=2)
    elif len(sys.argv) > 1 and sys.argv[1] == "example":
        # Executa simulação de exemplo
        run_example_simulation()
    else:
        # Interface gráfica principal
        try:
            import tkinter as tk
            from tkinter import ttk, messagebox, filedialog
            import json
            
            class PortfolioSimulatorGUI:
                """Interface gráfica principal do simulador."""
                
                def __init__(self, root):
                    """Inicializa a interface gráfica.
                    
                    Args:
                        root: Janela principal do tkinter
                    """
                    self.root = root
                    self.root.title("📊 Simulador Monte Carlo - Carteira de Investimentos")
                    self.root.geometry("1200x800")
                    self.root.configure(bg='#f0f0f0')
                    
                    # Variáveis
                    self.assets = []
                    self.simulator = None
                    self.results = None
                    
                    # Cria interface
                    self.create_widgets()
                    
                    # Carrega configurações
                    self.load_default_settings()
                
                def create_widgets(self):
                    """Cria os widgets da interface."""
                    # Notebook principal
                    notebook = ttk.Notebook(self.root)
                    notebook.pack(fill='both', expand=True, padx=10, pady=10)
                    
                    # Aba 1: Configuração da Carteira
                    self.create_portfolio_tab(notebook)
                    
                    # Aba 2: Parâmetros da Simulação
                    self.create_simulation_tab(notebook)
                    
                    # Aba 3: Resultados
                    self.create_results_tab(notebook)
                    
                    # Aba 4: Comparação
                    self.create_comparison_tab(notebook)
                
                def create_portfolio_tab(self, notebook):
                    """Cria aba de configuração da carteira."""
                    frame = ttk.Frame(notebook)
                    notebook.add(frame, text="🏦 Carteira")
                    
                    # Frame superior - Controles
                    control_frame = ttk.LabelFrame(frame, text="Controles", padding=10)
                    control_frame.pack(fill='x', padx=10, pady=5)
                    
                    ttk.Button(control_frame, text="➕ Adicionar Ativo", 
                              command=self.add_asset).pack(side='left', padx=5)
                    ttk.Button(control_frame, text="🗑️ Remover Selecionado", 
                              command=self.remove_asset).pack(side='left', padx=5)
                    ttk.Button(control_frame, text="💾 Salvar Carteira", 
                              command=self.save_portfolio).pack(side='left', padx=5)
                    ttk.Button(control_frame, text="📁 Carregar Carteira", 
                              command=self.load_portfolio).pack(side='left', padx=5)
                    ttk.Button(control_frame, text="🎲 Carteira Exemplo", 
                              command=self.load_sample_portfolio).pack(side='left', padx=5)
                    
                    # Treeview para ativos
                    tree_frame = ttk.LabelFrame(frame, text="Ativos da Carteira", padding=10)
                    tree_frame.pack(fill='both', expand=True, padx=10, pady=5)
                    
                    columns = ('Símbolo', 'Retorno (%)', 'Volatilidade (%)', 'Peso (%)', 'Setor')
                    self.assets_tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=15)
                    
                    for col in columns:
                        self.assets_tree.heading(col, text=col)
                        self.assets_tree.column(col, width=120, anchor='center')
                    
                    # Scrollbar
                    scrollbar = ttk.Scrollbar(tree_frame, orient='vertical', command=self.assets_tree.yview)
                    self.assets_tree.configure(yscrollcommand=scrollbar.set)
                    
                    self.assets_tree.pack(side='left', fill='both', expand=True)
                    scrollbar.pack(side='right', fill='y')
                    
                    # Frame inferior - Validação
                    validation_frame = ttk.LabelFrame(frame, text="Validação", padding=10)
                    validation_frame.pack(fill='x', padx=10, pady=5)
                    
                    ttk.Button(validation_frame, text="✅ Validar Carteira", 
                              command=self.validate_portfolio).pack(side='left', padx=5)
                    
                    self.validation_text = tk.Text(validation_frame, height=4, wrap='word')
                    self.validation_text.pack(fill='x', padx=5, pady=5)
                
                def create_simulation_tab(self, notebook):
                    """Cria aba de parâmetros da simulação."""
                    frame = ttk.Frame(notebook)
                    notebook.add(frame, text="⚙️ Simulação")
                    
                    # Frame de parâmetros
                    params_frame = ttk.LabelFrame(frame, text="Parâmetros da Simulação", padding=20)
                    params_frame.pack(fill='x', padx=10, pady=10)
                    
                    # Número de simulações
                    ttk.Label(params_frame, text="Número de Simulações:").grid(row=0, column=0, sticky='w', pady=5)
                    self.num_simulations_var = tk.IntVar(value=sim_config.DEFAULT_NUM_SIMULATIONS)
                    ttk.Entry(params_frame, textvariable=self.num_simulations_var, width=15).grid(row=0, column=1, padx=10, pady=5)
                    
                    # Horizonte temporal
                    ttk.Label(params_frame, text="Horizonte Temporal (dias):").grid(row=1, column=0, sticky='w', pady=5)
                    self.time_horizon_var = tk.IntVar(value=252)
                    ttk.Entry(params_frame, textvariable=self.time_horizon_var, width=15).grid(row=1, column=1, padx=10, pady=5)
                    
                    # Investimento inicial
                    ttk.Label(params_frame, text="Investimento Inicial (R$):").grid(row=2, column=0, sticky='w', pady=5)
                    self.initial_investment_var = tk.DoubleVar(value=100000.0)
                    ttk.Entry(params_frame, textvariable=self.initial_investment_var, width=15).grid(row=2, column=1, padx=10, pady=5)
                    
                    # Botões de ação
                    action_frame = ttk.LabelFrame(frame, text="Ações", padding=20)
                    action_frame.pack(fill='x', padx=10, pady=10)
                    
                    ttk.Button(action_frame, text="🚀 Executar Simulação", 
                              command=self.run_simulation, style='Accent.TButton').pack(side='left', padx=10)
                    ttk.Button(action_frame, text="📊 Gerar Gráficos", 
                              command=self.generate_charts).pack(side='left', padx=10)
                    ttk.Button(action_frame, text="📄 Gerar Relatório", 
                              command=self.generate_report).pack(side='left', padx=10)
                    
                    # Progress bar
                    self.progress_var = tk.DoubleVar()
                    self.progress_bar = ttk.Progressbar(frame, variable=self.progress_var, maximum=100)
                    self.progress_bar.pack(fill='x', padx=10, pady=10)
                    
                    # Status
                    self.status_var = tk.StringVar(value="Pronto para simulação")
                    ttk.Label(frame, textvariable=self.status_var, font=('Arial', 10, 'italic')).pack(pady=5)
                
                def create_results_tab(self, notebook):
                    """Cria aba de resultados."""
                    frame = ttk.Frame(notebook)
                    notebook.add(frame, text="📈 Resultados")
                    
                    # Frame de métricas
                    metrics_frame = ttk.LabelFrame(frame, text="Métricas Principais", padding=10)
                    metrics_frame.pack(fill='x', padx=10, pady=5)
                    
                    # Grid de métricas
                    self.metrics_labels = {}
                    metrics_names = [
                        ('Retorno Médio (%)', 'return_mean'),
                        ('Volatilidade (%)', 'volatility'),
                        ('VaR 95% (%)', 'var_95'),
                        ('CVaR 95% (%)', 'cvar_95'),
                        ('Sharpe Ratio', 'sharpe_ratio'),
                        ('Prob. Perda (%)', 'prob_loss')
                    ]
                    
                    for i, (name, key) in enumerate(metrics_names):
                        row, col = i // 3, (i % 3) * 2
                        ttk.Label(metrics_frame, text=f"{name}:").grid(row=row, column=col, sticky='w', padx=5, pady=2)
                        self.metrics_labels[key] = ttk.Label(metrics_frame, text="-", font=('Arial', 10, 'bold'))
                        self.metrics_labels[key].grid(row=row, column=col+1, sticky='w', padx=5, pady=2)
                    
                    # Área de texto para relatório
                    report_frame = ttk.LabelFrame(frame, text="Relatório Detalhado", padding=10)
                    report_frame.pack(fill='both', expand=True, padx=10, pady=5)
                    
                    self.report_text = tk.Text(report_frame, wrap='word', font=('Courier', 9))
                    report_scrollbar = ttk.Scrollbar(report_frame, orient='vertical', command=self.report_text.yview)
                    self.report_text.configure(yscrollcommand=report_scrollbar.set)
                    
                    self.report_text.pack(side='left', fill='both', expand=True)
                    report_scrollbar.pack(side='right', fill='y')
                
                def create_comparison_tab(self, notebook):
                    """Cria aba de comparação."""
                    frame = ttk.Frame(notebook)
                    notebook.add(frame, text="⚖️ Comparação")
                    
                    ttk.Label(frame, text="Funcionalidade de comparação será implementada em versão futura", 
                             font=('Arial', 12)).pack(expand=True)
                
                def load_default_settings(self):
                    """Carrega configurações padrão."""
                    # Carrega carteira de exemplo
                    self.load_sample_portfolio()
                
                def add_asset(self):
                    """Adiciona um novo ativo."""
                    dialog = AssetDialog(self.root)
                    if dialog.result:
                        self.assets.append(dialog.result)
                        self.update_assets_tree()
                
                def remove_asset(self):
                    """Remove ativo selecionado."""
                    selection = self.assets_tree.selection()
                    if selection:
                        index = self.assets_tree.index(selection[0])
                        del self.assets[index]
                        self.update_assets_tree()
                
                def update_assets_tree(self):
                    """Atualiza a árvore de ativos."""
                    # Limpa árvore
                    for item in self.assets_tree.get_children():
                        self.assets_tree.delete(item)
                    
                    # Adiciona ativos
                    for asset in self.assets:
                        self.assets_tree.insert('', 'end', values=(
                            asset.symbol,
                            f"{asset.expected_return:.1f}",
                            f"{asset.volatility:.1f}",
                            f"{asset.weight*100:.1f}",
                            asset.sector
                        ))
                
                def validate_portfolio(self):
                    """Valida a carteira atual."""
                    errors = DataValidatorGUI.validate_portfolio(self.assets)
                    
                    self.validation_text.delete(1.0, tk.END)
                    if errors:
                        self.validation_text.insert(tk.END, "❌ Erros encontrados:\n\n")
                        for error in errors:
                            self.validation_text.insert(tk.END, f"• {error}\n")
                    else:
                        self.validation_text.insert(tk.END, "✅ Carteira válida!\n\n")
                        self.validation_text.insert(tk.END, f"Total de ativos: {len(self.assets)}\n")
                        self.validation_text.insert(tk.END, f"Soma dos pesos: {sum(a.weight for a in self.assets):.3f}\n")
                
                def load_sample_portfolio(self):
                    """Carrega carteira de exemplo."""
                    self.assets = create_sample_portfolio()
                    self.update_assets_tree()
                    messagebox.showinfo("Sucesso", "Carteira de exemplo carregada!")
                
                def save_portfolio(self):
                    """Salva carteira em arquivo."""
                    if not self.assets:
                        messagebox.showwarning("Aviso", "Nenhum ativo para salvar")
                        return
                    
                    filename = filedialog.asksaveasfilename(
                        defaultextension=".json",
                        filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
                    )
                    
                    if filename:
                        try:
                            data = [{
                                'symbol': asset.symbol,
                                'expected_return': asset.expected_return,
                                'volatility': asset.volatility,
                                'weight': asset.weight,
                                'sector': asset.sector
                            } for asset in self.assets]
                            
                            with open(filename, 'w', encoding='utf-8') as f:
                                json.dump(data, f, indent=2, ensure_ascii=False)
                            
                            messagebox.showinfo("Sucesso", f"Carteira salva em {filename}")
                        except Exception as e:
                            messagebox.showerror("Erro", f"Erro ao salvar: {e}")
                
                def load_portfolio(self):
                    """Carrega carteira de arquivo."""
                    filename = filedialog.askopenfilename(
                        filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
                    )
                    
                    if filename:
                        try:
                            with open(filename, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                            
                            self.assets = [Asset(
                                item['symbol'],
                                item['expected_return'],
                                item['volatility'],
                                item['weight'],
                                item['sector']
                            ) for item in data]
                            
                            self.update_assets_tree()
                            messagebox.showinfo("Sucesso", f"Carteira carregada de {filename}")
                        except Exception as e:
                            messagebox.showerror("Erro", f"Erro ao carregar: {e}")
                
                def run_simulation(self):
                    """Executa a simulação Monte Carlo."""
                    if not self.assets:
                        messagebox.showwarning("Aviso", "Adicione ativos à carteira primeiro")
                        return
                    
                    # Valida carteira
                    errors = DataValidatorGUI.validate_portfolio(self.assets)
                    if errors:
                        messagebox.showerror("Erro", "Carteira inválida:\n\n" + "\n".join(errors[:5]))
                        return
                    
                    # Valida parâmetros
                    param_errors = DataValidatorGUI.validate_simulation_parameters(
                        self.num_simulations_var.get(),
                        self.time_horizon_var.get(),
                        self.initial_investment_var.get()
                    )
                    if param_errors:
                        messagebox.showerror("Erro", "Parâmetros inválidos:\n\n" + "\n".join(param_errors[:5]))
                        return
                    
                    # Executa simulação em thread separada
                    import threading
                    
                    def run_sim():
                        try:
                            self.status_var.set("Executando simulação...")
                            self.progress_var.set(0)
                            
                            self.simulator = PortfolioMonteCarloSimulator(self.assets)
                            
                            # Simula progresso
                            for i in range(10):
                                self.progress_var.set(i * 10)
                                self.root.update_idletasks()
                                import time
                                time.sleep(0.1)
                            
                            self.results = self.simulator.monte_carlo_simulation(
                                num_simulations=self.num_simulations_var.get(),
                                time_horizon=self.time_horizon_var.get(),
                                initial_investment=self.initial_investment_var.get()
                            )
                            
                            self.progress_var.set(100)
                            self.status_var.set("Simulação concluída!")
                            
                            # Atualiza métricas
                            self.update_metrics()
                            
                            messagebox.showinfo("Sucesso", "Simulação executada com sucesso!")
                            
                        except Exception as e:
                            self.status_var.set("Erro na simulação")
                            messagebox.showerror("Erro", f"Erro na simulação: {e}")
                        finally:
                            self.progress_var.set(0)
                    
                    thread = threading.Thread(target=run_sim)
                    thread.daemon = True
                    thread.start()
                
                def update_metrics(self):
                    """Atualiza as métricas na interface."""
                    if not self.results:
                        return
                    
                    returns = self.results.returns
                    
                    metrics = {
                        'return_mean': returns.mean(),
                        'volatility': returns.std(),
                        'var_95': np.percentile(returns, 5),
                        'cvar_95': returns[returns <= np.percentile(returns, 5)].mean(),
                        'sharpe_ratio': returns.mean() / returns.std() if returns.std() > 0 else 0,
                        'prob_loss': (returns < 0).mean() * 100
                    }
                    
                    # Atualiza labels
                    for key, value in metrics.items():
                        if key in self.metrics_labels:
                            if key == 'sharpe_ratio':
                                self.metrics_labels[key].config(text=f"{value:.3f}")
                            else:
                                self.metrics_labels[key].config(text=f"{value:.2f}")
                
                def generate_charts(self):
                    """Gera gráficos da simulação."""
                    if not self.results:
                        messagebox.showwarning("Aviso", "Execute a simulação primeiro")
                        return
                    
                    try:
                        self.simulator.plot_simulation_results(save_charts=True, show_charts=True)
                        messagebox.showinfo("Sucesso", "Gráficos gerados com sucesso!")
                    except Exception as e:
                        messagebox.showerror("Erro", f"Erro ao gerar gráficos: {e}")
                
                def generate_report(self):
                    """Gera relatório detalhado."""
                    if not self.results:
                        messagebox.showwarning("Aviso", "Execute a simulação primeiro")
                        return
                    
                    try:
                        report = self.simulator.generate_detailed_report()
                        self.report_text.delete(1.0, tk.END)
                        self.report_text.insert(tk.END, report)
                        messagebox.showinfo("Sucesso", "Relatório gerado com sucesso!")
                    except Exception as e:
                        messagebox.showerror("Erro", f"Erro ao gerar relatório: {e}")
            
            
            class AssetDialog:
                """Diálogo para adicionar/editar ativos."""
                
                def __init__(self, parent):
                    """Inicializa o diálogo.
                    
                    Args:
                        parent: Janela pai
                    """
                    self.result = None
                    
                    # Cria janela
                    self.dialog = tk.Toplevel(parent)
                    self.dialog.title("Adicionar Ativo")
                    self.dialog.geometry("400x300")
                    self.dialog.transient(parent)
                    self.dialog.grab_set()
                    
                    # Centraliza janela
                    self.dialog.geometry("+%d+%d" % (parent.winfo_rootx() + 50, parent.winfo_rooty() + 50))
                    
                    self.create_widgets()
                    
                    # Aguarda fechamento
                    self.dialog.wait_window()
                
                def create_widgets(self):
                    """Cria widgets do diálogo."""
                    # Frame principal
                    main_frame = ttk.Frame(self.dialog, padding=20)
                    main_frame.pack(fill='both', expand=True)
                    
                    # Campos
                    ttk.Label(main_frame, text="Símbolo:").grid(row=0, column=0, sticky='w', pady=5)
                    self.symbol_var = tk.StringVar()
                    ttk.Entry(main_frame, textvariable=self.symbol_var, width=20).grid(row=0, column=1, padx=10, pady=5)
                    
                    ttk.Label(main_frame, text="Retorno Esperado (%):").grid(row=1, column=0, sticky='w', pady=5)
                    self.return_var = tk.DoubleVar(value=10.0)
                    ttk.Entry(main_frame, textvariable=self.return_var, width=20).grid(row=1, column=1, padx=10, pady=5)
                    
                    ttk.Label(main_frame, text="Volatilidade (%):").grid(row=2, column=0, sticky='w', pady=5)
                    self.volatility_var = tk.DoubleVar(value=20.0)
                    ttk.Entry(main_frame, textvariable=self.volatility_var, width=20).grid(row=2, column=1, padx=10, pady=5)
                    
                    ttk.Label(main_frame, text="Peso (0-1):").grid(row=3, column=0, sticky='w', pady=5)
                    self.weight_var = tk.DoubleVar(value=0.2)
                    ttk.Entry(main_frame, textvariable=self.weight_var, width=20).grid(row=3, column=1, padx=10, pady=5)
                    
                    ttk.Label(main_frame, text="Setor:").grid(row=4, column=0, sticky='w', pady=5)
                    self.sector_var = tk.StringVar()
                    sector_combo = ttk.Combobox(main_frame, textvariable=self.sector_var, width=18)
                    sector_combo['values'] = ('Financeiro', 'Energia', 'Mineração', 'Consumo', 'Tecnologia', 'Saúde', 'Imobiliário')
                    sector_combo.grid(row=4, column=1, padx=10, pady=5)
                    
                    # Botões
                    button_frame = ttk.Frame(main_frame)
                    button_frame.grid(row=5, column=0, columnspan=2, pady=20)
                    
                    ttk.Button(button_frame, text="OK", command=self.ok_clicked).pack(side='left', padx=10)
                    ttk.Button(button_frame, text="Cancelar", command=self.cancel_clicked).pack(side='left', padx=10)
                
                def ok_clicked(self):
                    """Processa clique em OK."""
                    try:
                        # Valida dados
                        symbol = self.symbol_var.get().strip().upper()
                        if not symbol:
                            raise ValueError("Símbolo é obrigatório")
                        
                        expected_return = self.return_var.get()
                        volatility = self.volatility_var.get()
                        weight = self.weight_var.get()
                        sector = self.sector_var.get().strip()
                        
                        if not sector:
                            raise ValueError("Setor é obrigatório")
                        
                        # Cria ativo
                        asset = Asset(symbol, expected_return, volatility, weight, sector)
                        
                        # Valida ativo
                        errors = DataValidatorGUI.validate_asset(asset)
                        if errors:
                            raise ValueError("\n".join(errors))
                        
                        self.result = asset
                        self.dialog.destroy()
                        
                    except ValueError as e:
                        messagebox.showerror("Erro", str(e))
                
                def cancel_clicked(self):
                    """Processa clique em Cancelar."""
                    self.dialog.destroy()
            
            
            # Executa aplicação
            if __name__ == "__main__":
                root = tk.Tk()
                app = PortfolioSimulatorGUI(root)
                root.mainloop()
                
        except ImportError:
            print("❌ Tkinter não disponível. Executando simulação de exemplo...")
            run_example_simulation()