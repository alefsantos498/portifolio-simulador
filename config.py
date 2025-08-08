"""
Arquivo de configuração centralizada para o Simulador de Carteira Monte Carlo.

Este módulo contém todas as configurações do sistema, eliminando valores hardcoded
e facilitando a manutenção e personalização do simulador.

Author: Portfolio Monte Carlo Team
Version: 1.0.0
Date: 2024
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple
import logging


@dataclass
class SimulationConfig:
    """Configurações para simulação Monte Carlo."""
    
    # Parâmetros padrão da simulação
    DEFAULT_NUM_SIMULATIONS: int = 10000
    MIN_NUM_SIMULATIONS: int = 1000
    MAX_NUM_SIMULATIONS: int = 100000
    
    DEFAULT_TIME_HORIZON: int = 252  # 1 ano útil
    MIN_TIME_HORIZON: int = 30
    MAX_TIME_HORIZON: int = 1000
    
    DEFAULT_INITIAL_INVESTMENT: float = 100000.0
    MIN_INITIAL_INVESTMENT: float = 1000.0
    MAX_INITIAL_INVESTMENT: float = 10000000.0
    
    # Configurações de risco
    VAR_CONFIDENCE_LEVELS: List[float] = None
    CVAR_CONFIDENCE_LEVELS: List[float] = None
    PERCENTILES: List[float] = None
    
    def __post_init__(self):
        """Inicializa listas padrão após criação da instância."""
        if self.VAR_CONFIDENCE_LEVELS is None:
            self.VAR_CONFIDENCE_LEVELS = [0.01, 0.05, 0.10]
        if self.CVAR_CONFIDENCE_LEVELS is None:
            self.CVAR_CONFIDENCE_LEVELS = [0.01, 0.05, 0.10]
        if self.PERCENTILES is None:
            self.PERCENTILES = [5, 10, 25, 50, 75, 90, 95]


@dataclass
class UIConfig:
    """Configurações da interface gráfica."""
    
    # Dimensões da janela
    WINDOW_WIDTH: int = 1400
    WINDOW_HEIGHT: int = 900
    MIN_WINDOW_WIDTH: int = 1200
    MIN_WINDOW_HEIGHT: int = 800
    
    # Cores do tema
    BACKGROUND_COLOR: str = '#f0f0f0'
    PRIMARY_COLOR: str = '#2E86AB'
    SUCCESS_COLOR: str = '#28a745'
    WARNING_COLOR: str = '#ffc107'
    ERROR_COLOR: str = '#dc3545'
    
    # Fontes
    DEFAULT_FONT: Tuple[str, int] = ('Arial', 10)
    TITLE_FONT: Tuple[str, int, str] = ('Arial', 16, 'bold')
    SUBTITLE_FONT: Tuple[str, int, str] = ('Arial', 12, 'bold')
    CODE_FONT: Tuple[str, int] = ('Consolas', 10)
    
    # Configurações de gráficos
    FIGURE_SIZE: Tuple[int, int] = (12, 8)
    DPI: int = 100
    CHART_COLORS: List[str] = None
    
    def __post_init__(self):
        """Inicializa listas padrão após criação da instância."""
        if self.CHART_COLORS is None:
            self.CHART_COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#592E83']


@dataclass
class DataConfig:
    """Configurações para dados e validação."""
    
    # Validação de pesos
    WEIGHT_TOLERANCE: float = 0.01  # Tolerância para soma de pesos (1%)
    MIN_WEIGHT: float = 0.001  # Peso mínimo (0.1%)
    MAX_WEIGHT: float = 1.0    # Peso máximo (100%)
    
    # Validação de ativos
    MIN_ASSETS: int = 1
    MAX_ASSETS: int = 50
    ASSET_SYMBOL_MAX_LENGTH: int = 10
    
    # Setores padrão
    DEFAULT_SECTORS: List[str] = None
    
    # Configurações de dados simulados
    SIMULATION_SEED: int = 42
    DEFAULT_ANNUAL_RETURN: float = 0.10  # 10% ao ano
    DEFAULT_ANNUAL_VOLATILITY: float = 0.20  # 20% ao ano
    
    def __post_init__(self):
        """Inicializa listas padrão após criação da instância."""
        if self.DEFAULT_SECTORS is None:
            self.DEFAULT_SECTORS = [
                'Financeiro', 'Tecnologia', 'Energia', 'Saúde', 'Consumo',
                'Industrial', 'Materiais', 'Telecomunicações', 'Utilities', 'Imobiliário'
            ]


@dataclass
class LoggingConfig:
    """Configurações de logging."""
    
    # Níveis de log
    CONSOLE_LEVEL: str = 'INFO'
    FILE_LEVEL: str = 'DEBUG'
    
    # Formato das mensagens
    CONSOLE_FORMAT: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    FILE_FORMAT: str = '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
    
    # Arquivo de log
    LOG_FILE: str = 'portfolio_simulator.log'
    MAX_LOG_SIZE: int = 10 * 1024 * 1024  # 10MB
    BACKUP_COUNT: int = 5
    
    # Configurações específicas
    LOG_SIMULATION_PROGRESS: bool = True
    LOG_USER_ACTIONS: bool = True
    LOG_ERRORS_ONLY: bool = False


@dataclass
class FileConfig:
    """Configurações de arquivos e diretórios."""
    
    # Diretórios
    DATA_DIR: str = 'data'
    REPORTS_DIR: str = 'reports'
    CHARTS_DIR: str = 'charts'
    LOGS_DIR: str = 'logs'
    TEMP_DIR: str = 'temp'
    
    # Extensões suportadas
    SUPPORTED_IMPORT_FORMATS: List[str] = None
    SUPPORTED_EXPORT_FORMATS: List[str] = None
    SUPPORTED_IMAGE_FORMATS: List[str] = None
    
    # Configurações de arquivo
    DEFAULT_ENCODING: str = 'utf-8'
    CSV_DELIMITER: str = ','
    
    def __post_init__(self):
        """Inicializa listas padrão e cria diretórios."""
        if self.SUPPORTED_IMPORT_FORMATS is None:
            self.SUPPORTED_IMPORT_FORMATS = ['.csv', '.json', '.xlsx']
        if self.SUPPORTED_EXPORT_FORMATS is None:
            self.SUPPORTED_EXPORT_FORMATS = ['.csv', '.json', '.xlsx', '.pdf']
        if self.SUPPORTED_IMAGE_FORMATS is None:
            self.SUPPORTED_IMAGE_FORMATS = ['.png', '.jpg', '.pdf', '.svg']
        
        # Cria diretórios se não existirem
        for directory in [self.DATA_DIR, self.REPORTS_DIR, self.CHARTS_DIR, 
                         self.LOGS_DIR, self.TEMP_DIR]:
            os.makedirs(directory, exist_ok=True)


class ConfigManager:
    """Gerenciador centralizado de configurações."""
    
    def __init__(self):
        """Inicializa o gerenciador com todas as configurações."""
        self.simulation = SimulationConfig()
        self.ui = UIConfig()
        self.data = DataConfig()
        self.logging = LoggingConfig()
        self.files = FileConfig()
        
        # Configurações derivadas
        self._setup_derived_configs()
    
    def _setup_derived_configs(self):
        """Configura valores derivados de outras configurações."""
        # Ajusta configurações baseadas no ambiente
        if os.getenv('PORTFOLIO_ENV') == 'development':
            self.logging.CONSOLE_LEVEL = 'DEBUG'
            self.simulation.DEFAULT_NUM_SIMULATIONS = 1000  # Simulações mais rápidas
        elif os.getenv('PORTFOLIO_ENV') == 'production':
            self.logging.CONSOLE_LEVEL = 'WARNING'
            self.logging.LOG_ERRORS_ONLY = True
    
    def validate_config(self) -> bool:
        """Valida todas as configurações.
        
        Returns:
            bool: True se todas as configurações são válidas
            
        Raises:
            ValueError: Se alguma configuração é inválida
        """
        try:
            # Valida configurações de simulação
            assert self.simulation.MIN_NUM_SIMULATIONS <= self.simulation.DEFAULT_NUM_SIMULATIONS <= self.simulation.MAX_NUM_SIMULATIONS
            assert self.simulation.MIN_TIME_HORIZON <= self.simulation.DEFAULT_TIME_HORIZON <= self.simulation.MAX_TIME_HORIZON
            assert self.simulation.MIN_INITIAL_INVESTMENT <= self.simulation.DEFAULT_INITIAL_INVESTMENT <= self.simulation.MAX_INITIAL_INVESTMENT
            
            # Valida configurações de dados
            assert 0 < self.data.WEIGHT_TOLERANCE < 1
            assert 0 < self.data.MIN_WEIGHT < self.data.MAX_WEIGHT <= 1
            assert self.data.MIN_ASSETS <= self.data.MAX_ASSETS
            
            # Valida configurações de UI
            assert self.ui.MIN_WINDOW_WIDTH <= self.ui.WINDOW_WIDTH
            assert self.ui.MIN_WINDOW_HEIGHT <= self.ui.WINDOW_HEIGHT
            
            return True
            
        except AssertionError as e:
            raise ValueError(f"Configuração inválida: {e}")
    
    def get_portfolio_templates(self) -> Dict[str, Dict]:
        """Retorna templates de carteiras pré-configuradas.
        
        Returns:
            Dict: Dicionário com templates de carteiras
        """
        return {
            'conservadora': {
                'name': 'Carteira Conservadora',
                'description': 'Carteira focada em baixo risco e estabilidade',
                'assets': [
                    {'symbol': 'ITUB4.SA', 'weight': 0.4, 'sector': 'Financeiro', 'risk': 'Baixo'},
                    {'symbol': 'BBDC4.SA', 'weight': 0.4, 'sector': 'Financeiro', 'risk': 'Baixo'},
                    {'symbol': 'ABEV3.SA', 'weight': 0.2, 'sector': 'Consumo', 'risk': 'Baixo'}
                ],
                'expected_return': 0.08,
                'expected_volatility': 0.15
            },
            'equilibrada': {
                'name': 'Carteira Equilibrada',
                'description': 'Carteira balanceada entre risco e retorno',
                'assets': [
                    {'symbol': 'PETR4.SA', 'weight': 0.2, 'sector': 'Energia', 'risk': 'Médio'},
                    {'symbol': 'VALE3.SA', 'weight': 0.2, 'sector': 'Materiais', 'risk': 'Médio'},
                    {'symbol': 'ITUB4.SA', 'weight': 0.2, 'sector': 'Financeiro', 'risk': 'Baixo'},
                    {'symbol': 'BBDC4.SA', 'weight': 0.2, 'sector': 'Financeiro', 'risk': 'Baixo'},
                    {'symbol': 'ABEV3.SA', 'weight': 0.2, 'sector': 'Consumo', 'risk': 'Baixo'}
                ],
                'expected_return': 0.10,
                'expected_volatility': 0.18
            },
            'agressiva': {
                'name': 'Carteira Agressiva',
                'description': 'Carteira focada em alto retorno com maior risco',
                'assets': [
                    {'symbol': 'PETR4.SA', 'weight': 0.6, 'sector': 'Energia', 'risk': 'Alto'},
                    {'symbol': 'VALE3.SA', 'weight': 0.4, 'sector': 'Materiais', 'risk': 'Alto'}
                ],
                'expected_return': 0.15,
                'expected_volatility': 0.25
            }
        }
    
    def export_config(self, filepath: str) -> None:
        """Exporta configurações para arquivo JSON.
        
        Args:
            filepath: Caminho do arquivo para exportar
        """
        import json
        from dataclasses import asdict
        
        config_dict = {
            'simulation': asdict(self.simulation),
            'ui': asdict(self.ui),
            'data': asdict(self.data),
            'logging': asdict(self.logging),
            'files': asdict(self.files)
        }
        
        with open(filepath, 'w', encoding=self.files.DEFAULT_ENCODING) as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
    
    def import_config(self, filepath: str) -> None:
        """Importa configurações de arquivo JSON.
        
        Args:
            filepath: Caminho do arquivo para importar
        """
        import json
        
        with open(filepath, 'r', encoding=self.files.DEFAULT_ENCODING) as f:
            config_dict = json.load(f)
        
        # Atualiza configurações (implementação simplificada)
        for section, values in config_dict.items():
            if hasattr(self, section):
                config_obj = getattr(self, section)
                for key, value in values.items():
                    if hasattr(config_obj, key):
                        setattr(config_obj, key, value)


# Instância global de configuração
config = ConfigManager()


# Funções de conveniência
def get_simulation_config() -> SimulationConfig:
    """Retorna configurações de simulação."""
    return config.simulation


def get_ui_config() -> UIConfig:
    """Retorna configurações de interface."""
    return config.ui


def get_data_config() -> DataConfig:
    """Retorna configurações de dados."""
    return config.data


def get_logging_config() -> LoggingConfig:
    """Retorna configurações de logging."""
    return config.logging


def get_file_config() -> FileConfig:
    """Retorna configurações de arquivos."""
    return config.files