import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from portfolio_monte_carlo import PortfolioMonteCarloAnalyzer, Asset
import warnings
warnings.filterwarnings('ignore')

class TestPortfolioAnalyzer(PortfolioMonteCarloAnalyzer):
    def create_sample_data(self, tickers, num_days=500):
        """
        Cria dados simulados para teste
        """
        print(f"Criando dados simulados para: {tickers}")
        
        # Gera datas
        end_date = datetime.now()
        start_date = end_date - timedelta(days=num_days)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Simula preços iniciais realistas
        initial_prices = {
            'PETR4.SA': 25.50,
            'VALE3.SA': 65.80,
            'ITUB4.SA': 22.30,
            'BBDC4.SA': 18.90,
            'ABEV3.SA': 12.40
        }
        
        # Parâmetros de simulação por ativo (retorno médio diário, volatilidade)
        params = {
            'PETR4.SA': (0.0008, 0.035),   # Petrobras: maior volatilidade
            'VALE3.SA': (0.0006, 0.030),   # Vale: commodities
            'ITUB4.SA': (0.0004, 0.025),   # Itaú: banco, mais estável
            'BBDC4.SA': (0.0004, 0.025),   # Bradesco: banco
            'ABEV3.SA': (0.0003, 0.020)    # Ambev: consumo, mais estável
        }
        
        # Simula dados de preços
        data = {}
        for ticker in tickers:
            if ticker in initial_prices:
                mean_return, volatility = params[ticker]
                initial_price = initial_prices[ticker]
            else:
                # Valores padrão para outros tickers
                mean_return, volatility = 0.0005, 0.025
                initial_price = np.random.uniform(10, 100)
            
            # Simula retornos diários
            returns = np.random.normal(mean_return, volatility, len(dates))
            prices = [initial_price]
            
            for ret in returns[1:]:
                prices.append(prices[-1] * (1 + ret))
                
            data[ticker] = prices[:len(dates)]
        
        # Cria DataFrame
        df = pd.DataFrame(data, index=dates)
        
        # Calcula retornos
        returns = df.pct_change().dropna()
        
        # Define pesos equiponderados
        weights = np.array([1/len(tickers)] * len(tickers))
        
        self.portfolio_data = df
        self.returns_data = returns
        self.weights = weights
        
        print(f"Dados simulados criados com sucesso!")
        print(f"Período: {df.index[0].strftime('%Y-%m-%d')} a {df.index[-1].strftime('%Y-%m-%d')}")
        print(f"Ativos: {list(df.columns)}")
        print(f"Pesos da carteira: {dict(zip(df.columns, weights))}")
        
        # **CORREÇÃO: Criar e configurar os ativos na carteira**
        assets = []
        for i, ticker in enumerate(tickers):
            # Calcula métricas do ativo baseado nos dados simulados
            asset_returns = returns[ticker]
            expected_return = asset_returns.mean() * 252  # Anualizado
            volatility = asset_returns.std() * np.sqrt(252)  # Anualizada
            weight = weights[i]
            
            # Define setor baseado no ticker
            sector_map = {
                'PETR4.SA': 'Energia',
                'VALE3.SA': 'Mineração', 
                'ITUB4.SA': 'Financeiro',
                'BBDC4.SA': 'Financeiro',
                'ABEV3.SA': 'Consumo'
            }
            sector = sector_map.get(ticker, 'Outros')
            
            # Define nível de risco baseado na volatilidade
            if volatility < 0.20:
                risk_level = 'Baixo'
            elif volatility < 0.35:
                risk_level = 'Médio'
            else:
                risk_level = 'Alto'
            
            asset = Asset(
                symbol=ticker,
                weight=weight,
                sector=sector,
                risk_level=risk_level,
                expected_return=expected_return,
                volatility=volatility
            )
            assets.append(asset)
        
        # **CORREÇÃO: Configura a carteira no analisador**
        self.set_portfolio(assets)
        
        return df, returns, weights

def test_with_simulated_data():
    """
    Testa o simulador com dados simulados
    """
    print("\n🧪 SIMULADOR DE CARTEIRA - TESTE COM DADOS SIMULADOS")
    print("="*60)
    
    # Cria analisador de teste
    analyzer = TestPortfolioAnalyzer()
    
    # Define carteira brasileira
    tickers = ['PETR4.SA', 'VALE3.SA', 'ITUB4.SA', 'BBDC4.SA', 'ABEV3.SA']
    
    try:
        # Cria dados simulados e configura carteira
        analyzer.create_sample_data(tickers)
        
        print("\n📊 Executando Simulação Monte Carlo...")
        # Executa simulação
        results = analyzer.monte_carlo_simulation(
            num_simulations=10000,
            time_horizon=252,  # 1 ano
            initial_investment=100000  # R$ 100.000
        )
        
        # Gera relatório
        analyzer.generate_report()
        
        # Cria gráficos
        print("\n📈 Gerando gráficos...")
        analyzer.plot_simulation_results()
        
        print("\n✅ Simulação concluída com sucesso!")
        print("\n💡 NOTA: Esta simulação usa dados sintéticos baseados em")
        print("    características reais dos ativos brasileiros.")
        
    except Exception as e:
        print(f"❌ Erro na simulação: {e}")
        import traceback
        traceback.print_exc()

def test_different_portfolios():
    """
    Testa diferentes composições de carteira
    """
    print("\n🔄 COMPARANDO DIFERENTES CARTEIRAS")
    print("="*50)
    
    try:
        # **CARTEIRA 1: CONSERVADORA (Bancos + Consumo)**
        print("\n🛡️  CARTEIRA CONSERVADORA (Bancos + Consumo)")
        analyzer1 = TestPortfolioAnalyzer()
        tickers1 = ['ITUB4.SA', 'BBDC4.SA', 'ABEV3.SA']
        analyzer1.create_sample_data(tickers1)
        
        results1 = analyzer1.monte_carlo_simulation(num_simulations=5000, time_horizon=252)
        
        # **CARTEIRA 2: AGRESSIVA (Petróleo + Mineração)**
        print("\n⚡ CARTEIRA AGRESSIVA (Petróleo + Mineração)")
        analyzer2 = TestPortfolioAnalyzer()
        tickers2 = ['PETR4.SA', 'VALE3.SA']
        analyzer2.create_sample_data(tickers2)
        
        results2 = analyzer2.monte_carlo_simulation(num_simulations=5000, time_horizon=252)
        
        # Compara resultados
        print("\n📊 COMPARAÇÃO DE RESULTADOS:")
        print("-" * 40)
        
        # Métricas da carteira conservadora
        returns1 = results1.returns
        print(f"\n🛡️  CARTEIRA CONSERVADORA:")
        print(f"  Retorno Médio: {returns1.mean():.2f}%")
        print(f"  Volatilidade: {returns1.std():.2f}%")
        print(f"  VaR 95%: {np.percentile(returns1, 5):.2f}%")
        print(f"  Prob. Perda: {(returns1 < 0).mean()*100:.1f}%")
        
        # Métricas da carteira agressiva
        returns2 = results2.returns
        print(f"\n⚡ CARTEIRA AGRESSIVA:")
        print(f"  Retorno Médio: {returns2.mean():.2f}%")
        print(f"  Volatilidade: {returns2.std():.2f}%")
        print(f"  VaR 95%: {np.percentile(returns2, 5):.2f}%")
        print(f"  Prob. Perda: {(returns2 < 0).mean()*100:.1f}%")
        
        print("\n✅ Comparação concluída!")
        
    except Exception as e:
        print(f"❌ Erro na comparação: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 INICIANDO TESTES DO SIMULADOR MONTE CARLO")
    print("=" * 50)
    
    test_with_simulated_data()
    print("\n" + "=" * 50)
    test_different_portfolios()