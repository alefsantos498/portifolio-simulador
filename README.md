# 📊 Simulador Avançado de Carteira - Análise Monte Carlo

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-windows%20%7C%20linux%20%7C%20macos-lightgrey.svg)
![Status](https://img.shields.io/badge/status-stable-brightgreen.svg)

Ferramenta completa para análise de risco de carteiras de investimento usando simulação Monte Carlo com interface gráfica avançada e dados reais ou simulados.

## 🚀 Funcionalidades Principais

### 🖥️ Interface Gráfica Avançada
- **Interface moderna e intuitiva** com tkinter
- **Gestão completa de ativos** com edição inline
- **Validação em tempo real** de pesos e parâmetros
- **Múltiplas abas** para análise detalhada
- **Importação/Exportação** de carteiras (CSV/JSON)
- **Análise rápida** sem simulação completa

### 📊 Análise Monte Carlo
- **Simulação Monte Carlo** com milhares de cenários
- **Análise de risco completa** (VaR, CVaR, percentis)
- **Visualizações interativas** e relatórios detalhados
- **Dados simulados realistas** para testes
- **Suporte a carteiras diversificadas** (ações brasileiras)
- **Comparação de estratégias** de investimento

### 📈 Recursos Avançados
- **Análise por setores** e classificação de risco
- **Métricas de performance** (Sharpe, Sortino, Calmar)
- **Rebalanceamento automático** de carteiras
- **Análise de correlação** entre ativos
- **Exportação de dados** da simulação

## 📦 Instalação e Configuração

1. **Criar ambiente virtual:**
```bash
python -m venv venv
venv\Scripts\activate
```

2. **Instalar dependências:**
```bash
pip install -r requirements.txt
```

## 🎯 Como Usar

### 🖥️ Interface Gráfica Avançada (Recomendado)

```bash
python interface_grafica_avancada.py
```

**Funcionalidades da Interface:**
- ✅ **Gestão Avançada de Ativos:** Adicione, edite e remova ativos com validação
- ✅ **Edição Inline:** Clique duplo para editar pesos diretamente
- ✅ **Validação em Tempo Real:** Verificação automática de pesos e parâmetros
- ✅ **Análise Rápida:** Métricas básicas sem simulação completa
- ✅ **Múltiplas Abas:** Relatório, Gráficos, Análise Detalhada, Análise de Risco
- ✅ **Import/Export:** Salve e carregue carteiras em CSV ou JSON
- ✅ **Rebalanceamento:** Normalize pesos automaticamente
- ✅ **Análise por Setor:** Visualize distribuição por setores

### 🖥️ Interface Gráfica Básica

```bash
python interface_grafica.py
```

### 💻 Linha de Comando

#### Opção 1: Simulação com Dados Simulados

```bash
python test_simulator.py
```

Este é o método mais confiável e gera:
- Dados simulados realistas para ações brasileiras
- Análise completa de Monte Carlo
- Gráficos e relatórios detalhados
- Comparação entre diferentes carteiras

#### Opção 2: Dados Reais (Experimental)

```bash
python portfolio_monte_carlo_ssl_free.py
```

**Nota:** Pode apresentar problemas de SSL no Windows. Use a Interface Gráfica para garantir funcionamento.

## 📈 Métricas Calculadas

### 📊 Métricas Básicas
- **Retorno Esperado** e volatilidade
- **Sharpe Ratio**
- **Value at Risk (VaR)** em diferentes níveis de confiança
- **Conditional VaR (CVaR)**
- **Percentis de retorno** (5%, 25%, 50%, 75%, 95%)
- **Probabilidade de perda**
- **Cenários extremos** (melhor e pior caso)

### 🔍 Métricas Avançadas
- **Sortino Ratio** (risco de downside)
- **Calmar Ratio** (retorno vs. máximo drawdown)
- **Assimetria e Curtose** da distribuição
- **Coeficiente de Variação**
- **Máximo Drawdown**
- **Análise de Extremos**
- **Volatilidade por período** (diária, semanal, mensal, anual)

## 📊 Visualizações Geradas

### 🖥️ Interface Gráfica
1. **Evolução da carteira** com percentis ao longo do tempo
2. **Distribuição dos retornos** finais com histograma
3. **Box Plot** dos retornos para análise de outliers
4. **VaR por horizonte temporal** para análise de risco dinâmica

### 💻 Linha de Comando
1. **Evolução da carteira** ao longo do tempo
2. **Distribuição dos retornos** finais
3. **Percentis temporais** da carteira
4. **Análise de VaR/CVaR** por horizonte
5. **Comparação entre carteiras**

## ⚙️ Configurações

### 🎛️ Parâmetros Padrão
- **Número de simulações:** 10.000 (configurável: 1.000 - 100.000)
- **Horizonte temporal:** 252 dias (configurável: 30 - 1.000 dias)
- **Investimento inicial:** R$ 100.000 (configurável)
- **Seed para reprodutibilidade:** Opcional

### 💼 Carteiras Pré-configuradas
- **Conservadora:** ITUB4, BBDC4, ABEV3
- **Agressiva:** PETR4, VALE3
- **Equilibrada:** Mix diversificado
- **Personalizada:** Crie sua própria carteira

## 🎯 Casos de Uso

- **Gestão de risco** de carteiras institucionais
- **Planejamento financeiro** pessoal e familiar
- **Análise de investimentos** para consultores
- **Comparação de estratégias** de alocação
- **Educação financeira** e simulações acadêmicas
- **Backtesting** de estratégias de investimento
- **Análise de stress testing** de carteiras

## 📁 Estrutura do Projeto
carteirasimulador/
├── interface_grafica_avancada.py    # 🖥️ Interface gráfica principal (RECOMENDADO)
├── interface_grafica.py             # 🖥️ Interface gráfica básica
├── test_simulator.py                # 💻 Simulação com dados simulados
├── portfolio_monte_carlo.py         # 🧮 Classe principal do simulador
├── portfolio_monte_carlo_ssl_free.py # 💻 Versão com dados reais
├── requirements.txt                 # 📦 Dependências do projeto
└── README.md                        # 📖 Este arquivo

## 🔧 Dependências
tkinter          # Interface gráfica (incluído no Python)
matplotlib       # Gráficos e visualizações
numpy           # Computação numérica
pandas          # Manipulação de dados
yfinance        # Dados financeiros (opcional)
scipy           # Estatísticas avançadas
seaborn         # Visualizações estatísticas

## ⚠️ Limitações e Considerações

- **Modelo:** Assume distribuição normal dos retornos
- **Dados:** Baseado em dados históricos ou simulados
- **Custos:** Não considera custos de transação e impostos
- **Correlações:** Assume correlações constantes ao longo do tempo
- **Liquidez:** Não considera restrições de liquidez
- **Eventos extremos:** Pode subestimar riscos de cauda (tail risks)

## 🔧 Solução de Problemas

### 🐛 Problemas Comuns

1. **Erro de SSL/Certificados:**
   - Use a interface gráfica com dados simulados
   - Ou execute `python test_simulator.py`

2. **Erro de importação tkinter:**
   - No Ubuntu/Debian: `sudo apt-get install python3-tk`
   - No CentOS/RHEL: `sudo yum install tkinter`

3. **Problemas de caminho:**
   - Evite caminhos com espaços ou caracteres especiais
   - Mova para `C:\carteirasimulador` se necessário

4. **Performance lenta:**
   - Reduza o número de simulações para testes
   - Use dados simulados em vez de dados reais

### 💡 Dicas de Uso

- **Primeira vez:** Comece com a interface gráfica avançada
- **Testes rápidos:** Use análise rápida antes da simulação completa
- **Carteiras grandes:** Normalize os pesos automaticamente
- **Comparações:** Use a funcionalidade de comparação de carteiras
- **Dados:** Prefira dados simulados para maior confiabilidade

## 🆕 Novidades da Versão Avançada

### ✨ Interface Gráfica Avançada
- 🎨 **Design moderno** com estilos personalizados
- 📝 **Edição inline** de ativos e pesos
- ✅ **Validação em tempo real** com feedback visual
- 📊 **Múltiplas abas** para análise completa
- 💾 **Import/Export** de carteiras
- ⚡ **Análise rápida** sem simulação
- 🔄 **Rebalanceamento automático**
- 🏢 **Análise por setores**
- 📈 **Métricas avançadas** de performance
- 🎯 **Classificação de risco** automática

### 📊 Análises Expandidas
- 🔍 **Análise detalhada** com estatísticas descritivas
- ⚠️ **Análise de risco** com múltiplos VaRs
- 📉 **Análise de drawdown** completa
- 🎲 **Probabilidades de risco** em diferentes níveis
- 📊 **Métricas de volatilidade** por período
- 💡 **Recomendações automáticas** baseadas no risco

## 📝 Licença

Este projeto é de uso livre para fins educacionais e de pesquisa.

---

**💡 Dica:** Para a melhor experiência, use a interface gráfica avançada executando `python interface_grafica_avancada.py`

## 🎬 Demonstração

### 📺 Vídeo Completo
[![Portfolio Simulator Demo](https://img.shields.io/badge/▶️_Assistir_Demo-YouTube-red?style=for-the-badge&logo=youtube)](https://youtu.be/nMeP8HGJF3I)

[![Demonstração do Portfolio Simulator](https://img.youtube.com/vi/nMeP8HGJF3I/maxresdefault.jpg)](https://youtu.be/nMeP8HGJF3I)

### 🖼️ Interface Principal
![Interface do Simulador](screenshots/tela.png)

### 📺 Funcionalidades
- ✅ Simulação Monte Carlo em tempo real
- ✅ Interface gráfica avançada
- ✅ Análise de risco detalhada
- ✅ Relatórios profissionais
### 🎥 Demonstração em Vídeo
[![Demo](https://img.shields.io/badge/▶️_Ver_Demo-YouTube-red?style=for-the-badge)](https://youtu.be/nMeP8HGJF3I)