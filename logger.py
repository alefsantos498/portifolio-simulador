"""
Sistema de logging robusto para o Simulador de Carteira Monte Carlo.

Este módulo fornece funcionalidades avançadas de logging incluindo:
- Logging para console e arquivo
- Rotação automática de logs
- Diferentes níveis de log por componente
- Formatação personalizada
- Logging de performance e métricas

Author: Portfolio Monte Carlo Team
Version: 1.0.0
Date: 2024
"""

import logging
import logging.handlers
import os
import sys
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Optional
import time
import traceback

from config import get_logging_config, get_file_config


class ColoredFormatter(logging.Formatter):
    """Formatter que adiciona cores ao output do console."""
    
    # Códigos de cor ANSI
    COLORS = {
        'DEBUG': '\033[36m',      # Ciano
        'INFO': '\033[32m',       # Verde
        'WARNING': '\033[33m',    # Amarelo
        'ERROR': '\033[31m',      # Vermelho
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }
    
    def format(self, record):
        """Formata o registro com cores."""
        # Aplica cor baseada no nível
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        
        # Formata a mensagem
        formatted = super().format(record)
        
        # Adiciona cor apenas se o output for um terminal
        if hasattr(sys.stderr, 'isatty') and sys.stderr.isatty():
            return f"{color}{formatted}{reset}"
        return formatted


class PerformanceLogger:
    """Logger especializado para métricas de performance."""
    
    def __init__(self, name: str):
        """Inicializa o logger de performance.
        
        Args:
            name: Nome do logger
        """
        self.logger = logging.getLogger(f"{name}.performance")
        self.start_times = {}
    
    def start_timer(self, operation: str) -> None:
        """Inicia timer para uma operação.
        
        Args:
            operation: Nome da operação
        """
        self.start_times[operation] = time.time()
        self.logger.debug(f"Iniciando operação: {operation}")
    
    def end_timer(self, operation: str) -> float:
        """Finaliza timer e registra tempo decorrido.
        
        Args:
            operation: Nome da operação
            
        Returns:
            float: Tempo decorrido em segundos
        """
        if operation not in self.start_times:
            self.logger.warning(f"Timer não encontrado para operação: {operation}")
            return 0.0
        
        elapsed = time.time() - self.start_times[operation]
        del self.start_times[operation]
        
        self.logger.info(f"Operação '{operation}' concluída em {elapsed:.3f}s")
        return elapsed
    
    def log_memory_usage(self, operation: str) -> None:
        """Registra uso de memória para uma operação.
        
        Args:
            operation: Nome da operação
        """
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            self.logger.info(f"Uso de memória em '{operation}': {memory_mb:.1f} MB")
        except ImportError:
            self.logger.debug("psutil não disponível para monitoramento de memória")


class SimulatorLogger:
    """Logger principal do simulador com funcionalidades avançadas."""
    
    def __init__(self, name: str = "portfolio_simulator"):
        """Inicializa o logger do simulador.
        
        Args:
            name: Nome base do logger
        """
        self.name = name
        self.logger = logging.getLogger(name)
        self.performance = PerformanceLogger(name)
        
        # Configurações
        self.log_config = get_logging_config()
        self.file_config = get_file_config()
        
        # Setup inicial
        self._setup_logger()
        
        # Contadores para estatísticas
        self.stats = {
            'errors': 0,
            'warnings': 0,
            'simulations': 0,
            'user_actions': 0
        }
    
    def _setup_logger(self) -> None:
        """Configura handlers e formatters do logger."""
        # Remove handlers existentes
        self.logger.handlers.clear()
        
        # Define nível base
        self.logger.setLevel(logging.DEBUG)
        
        # Handler para console
        if not self.log_config.LOG_ERRORS_ONLY:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(getattr(logging, self.log_config.CONSOLE_LEVEL))
            
            console_formatter = ColoredFormatter(self.log_config.CONSOLE_FORMAT)
            console_handler.setFormatter(console_formatter)
            
            self.logger.addHandler(console_handler)
        
        # Handler para arquivo com rotação
        log_file_path = os.path.join(self.file_config.LOGS_DIR, self.log_config.LOG_FILE)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file_path,
            maxBytes=self.log_config.MAX_LOG_SIZE,
            backupCount=self.log_config.BACKUP_COUNT,
            encoding=self.file_config.DEFAULT_ENCODING
        )
        file_handler.setLevel(getattr(logging, self.log_config.FILE_LEVEL))
        
        file_formatter = logging.Formatter(self.log_config.FILE_FORMAT)
        file_handler.setFormatter(file_formatter)
        
        self.logger.addHandler(file_handler)
        
        # Log inicial
        self.logger.info(f"Logger inicializado: {self.name}")
        self.logger.debug(f"Configurações: Console={self.log_config.CONSOLE_LEVEL}, Arquivo={self.log_config.FILE_LEVEL}")
    
    def debug(self, message: str, **kwargs) -> None:
        """Log de debug com contexto adicional."""
        self.logger.debug(message, extra=kwargs)
    
    def info(self, message: str, **kwargs) -> None:
        """Log de informação com contexto adicional."""
        self.logger.info(message, extra=kwargs)
    
    def warning(self, message: str, **kwargs) -> None:
        """Log de aviso com estatísticas."""
        self.stats['warnings'] += 1
        self.logger.warning(message, extra=kwargs)
    
    def error(self, message: str, exception: Optional[Exception] = None, **kwargs) -> None:
        """Log de erro com stack trace opcional."""
        self.stats['errors'] += 1
        
        if exception:
            self.logger.error(f"{message}: {str(exception)}", extra=kwargs)
            self.logger.debug(f"Stack trace: {traceback.format_exc()}")
        else:
            self.logger.error(message, extra=kwargs)
    
    def critical(self, message: str, exception: Optional[Exception] = None, **kwargs) -> None:
        """Log crítico com informações detalhadas."""
        self.stats['errors'] += 1
        
        if exception:
            self.logger.critical(f"{message}: {str(exception)}", extra=kwargs)
            self.logger.critical(f"Stack trace: {traceback.format_exc()}")
        else:
            self.logger.critical(message, extra=kwargs)
    
    def log_simulation_start(self, num_simulations: int, time_horizon: int, 
                           initial_investment: float, assets: list) -> None:
        """Log específico para início de simulação."""
        if self.log_config.LOG_SIMULATION_PROGRESS:
            self.stats['simulations'] += 1
            self.info(
                f"Iniciando simulação Monte Carlo",
                num_simulations=num_simulations,
                time_horizon=time_horizon,
                initial_investment=initial_investment,
                num_assets=len(assets),
                assets=assets
            )
            self.performance.start_timer("monte_carlo_simulation")
    
    def log_simulation_progress(self, current: int, total: int) -> None:
        """Log de progresso da simulação."""
        if self.log_config.LOG_SIMULATION_PROGRESS and current % (total // 10) == 0:
            progress = (current / total) * 100
            self.debug(f"Progresso da simulação: {progress:.1f}% ({current}/{total})")
    
    def log_simulation_end(self, success: bool, results_summary: dict = None) -> None:
        """Log específico para fim de simulação."""
        if self.log_config.LOG_SIMULATION_PROGRESS:
            elapsed = self.performance.end_timer("monte_carlo_simulation")
            
            if success:
                self.info(
                    f"Simulação concluída com sucesso em {elapsed:.2f}s",
                    **results_summary if results_summary else {}
                )
            else:
                self.error("Simulação falhou")
    
    def log_user_action(self, action: str, details: dict = None) -> None:
        """Log de ações do usuário."""
        if self.log_config.LOG_USER_ACTIONS:
            self.stats['user_actions'] += 1
            self.info(f"Ação do usuário: {action}", **(details or {}))
    
    def log_validation_error(self, field: str, value: Any, reason: str) -> None:
        """Log específico para erros de validação."""
        self.warning(
            f"Erro de validação",
            field=field,
            value=value,
            reason=reason
        )
    
    def log_data_import(self, source: str, records_count: int, success: bool) -> None:
        """Log de importação de dados."""
        if success:
            self.info(f"Dados importados com sucesso", source=source, records=records_count)
        else:
            self.error(f"Falha na importação de dados", source=source)
    
    def log_export(self, destination: str, format_type: str, success: bool) -> None:
        """Log de exportação de dados."""
        if success:
            self.info(f"Dados exportados com sucesso", destination=destination, format=format_type)
        else:
            self.error(f"Falha na exportação de dados", destination=destination, format=format_type)
    
    def get_stats(self) -> dict:
        """Retorna estatísticas do logger."""
        return self.stats.copy()
    
    def reset_stats(self) -> None:
        """Reseta estatísticas do logger."""
        self.stats = {key: 0 for key in self.stats}
        self.info("Estatísticas do logger resetadas")


def timed_operation(logger: SimulatorLogger, operation_name: str):
    """Decorator para medir tempo de operações.
    
    Args:
        logger: Instância do logger
        operation_name: Nome da operação para logging
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger.performance.start_timer(operation_name)
            try:
                result = func(*args, **kwargs)
                logger.performance.end_timer(operation_name)
                return result
            except Exception as e:
                logger.performance.end_timer(operation_name)
                logger.error(f"Erro em {operation_name}", exception=e)
                raise
        return wrapper
    return decorator


def log_exceptions(logger: SimulatorLogger):
    """Decorator para capturar e logar exceções.
    
    Args:
        logger: Instância do logger
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(f"Exceção em {func.__name__}", exception=e)
                raise
        return wrapper
    return decorator


# Instância global do logger
logger = SimulatorLogger()


# Funções de conveniência
def get_logger(name: str = None) -> SimulatorLogger:
    """Retorna instância do logger.
    
    Args:
        name: Nome específico do logger (opcional)
        
    Returns:
        SimulatorLogger: Instância do logger
    """
    if name:
        return SimulatorLogger(name)
    return logger


def setup_logging(level: str = None) -> None:
    """Configura logging global.
    
    Args:
        level: Nível de logging (opcional)
    """
    if level:
        logger.log_config.CONSOLE_LEVEL = level
        logger._setup_logger()