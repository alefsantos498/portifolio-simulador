import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pandas as pd
from datetime import datetime
import threading
import json
import csv
from portfolio_monte_carlo import PortfolioMonteCarloAnalyzer
from test_simulator import TestPortfolioAnalyzer
import warnings
warnings.filterwarnings('ignore')

class AdvancedPortfolioSimulatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📊 Simulador Avançado de Carteira Monte Carlo")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        # Variáveis
        self.analyzer = None
        self.simulation_running = False
        self.portfolio_data = []  # Lista de dicionários com dados dos ativos
        
        # Configuração do estilo
        self.setup_styles()
        
        # Criação da interface
        self.create_widgets()
        
        # Carrega carteira padrão
        self.load_default_portfolio()
        
    def setup_styles(self):
        """Configura estilos personalizados"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Estilo para botões
        style.configure('Action.TButton', 
                       font=('Arial', 10, 'bold'),
                       padding=10)
        
        style.configure('Small.TButton', 
                       font=('Arial', 8),
                       padding=5)
        
        # Estilo para labels de título
        style.configure('Title.TLabel',
                       font=('Arial', 12, 'bold'),
                       background='#f0f0f0')
        
        # Estilo para Treeview
        style.configure('Portfolio.Treeview',
                       font=('Arial', 9),
                       rowheight=25)
        
        style.configure('Portfolio.Treeview.Heading',
                       font=('Arial', 10, 'bold'))
        
    def create_widgets(self):
        """Cria todos os widgets da interface"""
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configuração de grid
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Título
        title_label = ttk.Label(main_frame, 
                               text="📊 Simulador Avançado de Carteira Monte Carlo",
                               style='Title.TLabel',
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Frame de configuração (esquerda)
        self.create_config_frame(main_frame)
        
        # Frame de resultados (direita)
        self.create_results_frame(main_frame)
        
    def create_config_frame(self, parent):
        """Cria frame de configuração avançado"""
        config_frame = ttk.LabelFrame(parent, text="⚙️ Configurações Avançadas", padding="10")
        config_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        config_frame.columnconfigure(0, weight=1)
        
        # Seção de Carteira
        portfolio_section = ttk.LabelFrame(config_frame, text="💼 Gestão Avançada da Carteira", padding="10")
        portfolio_section.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        portfolio_section.columnconfigure(0, weight=1)
        
        # Toolbar da carteira
        toolbar_frame = ttk.Frame(portfolio_section)
        toolbar_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Botões de ação da carteira
        ttk.Button(toolbar_frame, text="➕ Adicionar", 
                  command=self.add_asset_advanced, 
                  style='Small.TButton').grid(row=0, column=0, padx=(0, 5))
        
        ttk.Button(toolbar_frame, text="✏️ Editar", 
                  command=self.edit_selected_asset, 
                  style='Small.TButton').grid(row=0, column=1, padx=(0, 5))
        
        ttk.Button(toolbar_frame, text="🗑️ Remover", 
                  command=self.remove_selected_asset, 
                  style='Small.TButton').grid(row=0, column=2, padx=(0, 5))
        
        ttk.Button(toolbar_frame, text="⚖️ Rebalancear", 
                  command=self.rebalance_portfolio, 
                  style='Small.TButton').grid(row=0, column=3, padx=(0, 5))
        
        ttk.Button(toolbar_frame, text="🔄 Normalizar", 
                  command=self.normalize_weights, 
                  style='Small.TButton').grid(row=0, column=4, padx=(0, 5))
        
        # Segunda linha de botões
        toolbar_frame2 = ttk.Frame(portfolio_section)
        toolbar_frame2.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Button(toolbar_frame2, text="💾 Salvar Carteira", 
                  command=self.save_portfolio, 
                  style='Small.TButton').grid(row=0, column=0, padx=(0, 5))
        
        ttk.Button(toolbar_frame2, text="📂 Carregar Carteira", 
                  command=self.load_portfolio, 
                  style='Small.TButton').grid(row=0, column=1, padx=(0, 5))
        
        ttk.Button(toolbar_frame2, text="📋 Importar CSV", 
                  command=self.import_from_csv, 
                  style='Small.TButton').grid(row=0, column=2, padx=(0, 5))
        
        ttk.Button(toolbar_frame2, text="📤 Exportar CSV", 
                  command=self.export_to_csv, 
                  style='Small.TButton').grid(row=0, column=3, padx=(0, 5))
        
        # Treeview para exibir ativos
        tree_frame = ttk.Frame(portfolio_section)
        tree_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)
        
        # Configuração do Treeview
        columns = ('Ativo', 'Peso (%)', 'Valor (R$)', 'Setor', 'Risco')
        self.portfolio_tree = ttk.Treeview(tree_frame, columns=columns, show='headings', 
                                          style='Portfolio.Treeview', height=8)
        
        # Configuração das colunas
        self.portfolio_tree.heading('Ativo', text='Ativo')
        self.portfolio_tree.heading('Peso (%)', text='Peso (%)')
        self.portfolio_tree.heading('Valor (R$)', text='Valor (R$)')
        self.portfolio_tree.heading('Setor', text='Setor')
        self.portfolio_tree.heading('Risco', text='Risco')
        
        self.portfolio_tree.column('Ativo', width=80, anchor='center')
        self.portfolio_tree.column('Peso (%)', width=70, anchor='center')
        self.portfolio_tree.column('Valor (R$)', width=90, anchor='center')
        self.portfolio_tree.column('Setor', width=100, anchor='center')
        self.portfolio_tree.column('Risco', width=70, anchor='center')
        
        # Scrollbar para o Treeview
        tree_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.portfolio_tree.yview)
        self.portfolio_tree.configure(yscrollcommand=tree_scrollbar.set)
        
        self.portfolio_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        tree_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Bind para duplo clique
        self.portfolio_tree.bind('<Double-1>', lambda e: self.edit_selected_asset())
        
        # Frame de informações da carteira
        info_frame = ttk.LabelFrame(portfolio_section, text="📊 Informações da Carteira", padding="5")
        info_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Labels de informação
        self.total_weight_var = tk.StringVar(value="Total: 0.0%")
        self.total_value_var = tk.StringVar(value="Valor Total: R$ 0,00")
        self.num_assets_var = tk.StringVar(value="Ativos: 0")
        
        ttk.Label(info_frame, textvariable=self.total_weight_var, 
                 font=('Arial', 9, 'bold')).grid(row=0, column=0, sticky=tk.W, padx=5)
        ttk.Label(info_frame, textvariable=self.total_value_var, 
                 font=('Arial', 9, 'bold')).grid(row=0, column=1, sticky=tk.W, padx=5)
        ttk.Label(info_frame, textvariable=self.num_assets_var, 
                 font=('Arial', 9, 'bold')).grid(row=0, column=2, sticky=tk.W, padx=5)
        
        # Seção de Parâmetros
        params_section = ttk.LabelFrame(config_frame, text="🎯 Parâmetros da Simulação", padding="10")
        params_section.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Grid de parâmetros
        ttk.Label(params_section, text="Simulações:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.num_simulations = tk.StringVar(value="10000")
        sim_entry = ttk.Entry(params_section, textvariable=self.num_simulations, width=15)
        sim_entry.grid(row=0, column=1, sticky=tk.W, pady=2, padx=(5, 0))
        
        ttk.Label(params_section, text="Horizonte (dias):").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.time_horizon = tk.StringVar(value="252")
        horizon_entry = ttk.Entry(params_section, textvariable=self.time_horizon, width=15)
        horizon_entry.grid(row=1, column=1, sticky=tk.W, pady=2, padx=(5, 0))
        
        ttk.Label(params_section, text="Investimento (R$):").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.initial_investment = tk.StringVar(value="100000")
        invest_entry = ttk.Entry(params_section, textvariable=self.initial_investment, width=15)
        invest_entry.grid(row=2, column=1, sticky=tk.W, pady=2, padx=(5, 0))
        
        # Validação em tempo real
        sim_entry.bind('<KeyRelease>', self.validate_parameters)
        horizon_entry.bind('<KeyRelease>', self.validate_parameters)
        invest_entry.bind('<KeyRelease>', self.validate_parameters)
        
        # Configurações avançadas
        advanced_frame = ttk.LabelFrame(params_section, text="⚙️ Configurações Avançadas", padding="5")
        advanced_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Checkbox para usar dados reais
        self.use_real_data = tk.BooleanVar(value=False)
        ttk.Checkbutton(advanced_frame, text="Usar dados reais (yfinance)", 
                       variable=self.use_real_data).grid(row=0, column=0, sticky=tk.W)
        
        # Checkbox para análise de correlação
        self.analyze_correlation = tk.BooleanVar(value=True)
        ttk.Checkbutton(advanced_frame, text="Análise de correlação", 
                       variable=self.analyze_correlation).grid(row=1, column=0, sticky=tk.W)
        
        # Seed para reprodutibilidade
        ttk.Label(advanced_frame, text="Seed (opcional):").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.random_seed = tk.StringVar()
        ttk.Entry(advanced_frame, textvariable=self.random_seed, width=15).grid(row=2, column=1, sticky=tk.W, pady=2)
        
        # Botões de ação
        buttons_frame = ttk.Frame(config_frame)
        buttons_frame.grid(row=2, column=0, pady=(20, 0))
        
        ttk.Button(buttons_frame, text="🚀 Executar Simulação", 
                  command=self.run_simulation, 
                  style='Action.TButton').grid(row=0, column=0, padx=(0, 10))
        
        ttk.Button(buttons_frame, text="📊 Análise Rápida", 
                  command=self.quick_analysis).grid(row=0, column=1, padx=(0, 10))
        
        ttk.Button(buttons_frame, text="🔄 Comparar Carteiras", 
                  command=self.compare_portfolios).grid(row=0, column=2)
        
        # Barra de progresso
        self.progress = ttk.Progressbar(config_frame, mode='indeterminate')
        self.progress.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Status
        self.status_var = tk.StringVar(value="Pronto para simulação")
        status_label = ttk.Label(config_frame, textvariable=self.status_var)
        status_label.grid(row=4, column=0, pady=(5, 0))
        
    def create_results_frame(self, parent):
        """Cria frame de resultados"""
        results_frame = ttk.LabelFrame(parent, text="📈 Resultados e Análises", padding="10")
        results_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        
        # Notebook para abas
        self.notebook = ttk.Notebook(results_frame)
        self.notebook.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # Abas
        self.create_report_tab()
        self.create_charts_tab()
        self.create_analysis_tab()
        self.create_risk_tab()
        
        # Botões de exportação
        export_frame = ttk.Frame(results_frame)
        export_frame.grid(row=1, column=0, sticky=tk.W)
        
        ttk.Button(export_frame, text="💾 Salvar Relatório", 
                  command=self.save_report).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(export_frame, text="🖼️ Salvar Gráficos", 
                  command=self.save_charts).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(export_frame, text="📊 Exportar Dados", 
                  command=self.export_simulation_data).grid(row=0, column=2)
        
    def create_report_tab(self):
        """Cria aba de relatório"""
        report_frame = ttk.Frame(self.notebook)
        self.notebook.add(report_frame, text="📋 Relatório")
        
        # Text widget com scrollbar
        text_frame = ttk.Frame(report_frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.report_text = tk.Text(text_frame, wrap=tk.WORD, font=('Consolas', 10))
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=scrollbar.set)
        
        self.report_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Texto inicial
        self.report_text.insert(tk.END, "Aguardando execução da simulação...\n\n")
        self.report_text.insert(tk.END, "📊 Simulador Avançado de Carteira:\n")
        self.report_text.insert(tk.END, "• Gestão completa de ativos\n")
        self.report_text.insert(tk.END, "• Análise de risco avançada\n")
        self.report_text.insert(tk.END, "• Importação/Exportação de carteiras\n")
        self.report_text.insert(tk.END, "• Validação em tempo real\n")
        
    def create_charts_tab(self):
        """Cria aba de gráficos"""
        charts_frame = ttk.Frame(self.notebook)
        self.notebook.add(charts_frame, text="📊 Gráficos")
        
        self.chart_frame = ttk.Frame(charts_frame)
        self.chart_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        initial_label = ttk.Label(self.chart_frame, 
                                 text="Os gráficos aparecerão aqui após a simulação",
                                 font=('Arial', 12))
        initial_label.pack(expand=True)
        
    def create_analysis_tab(self):
        """Cria aba de análise detalhada"""
        analysis_frame = ttk.Frame(self.notebook)
        self.notebook.add(analysis_frame, text="🔍 Análise Detalhada")
        
        # Frame para análise
        self.analysis_frame = ttk.Frame(analysis_frame)
        self.analysis_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Text widget para análise
        self.analysis_text = tk.Text(self.analysis_frame, wrap=tk.WORD, font=('Consolas', 9))
        analysis_scrollbar = ttk.Scrollbar(self.analysis_frame, orient=tk.VERTICAL, command=self.analysis_text.yview)
        self.analysis_text.configure(yscrollcommand=analysis_scrollbar.set)
        
        self.analysis_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        analysis_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
    def create_risk_tab(self):
        """Cria aba de análise de risco"""
        risk_frame = ttk.Frame(self.notebook)
        self.notebook.add(risk_frame, text="⚠️ Análise de Risco")
        
        self.risk_frame = ttk.Frame(risk_frame)
        self.risk_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Text widget para risco
        self.risk_text = tk.Text(self.risk_frame, wrap=tk.WORD, font=('Consolas', 9))
        risk_scrollbar = ttk.Scrollbar(self.risk_frame, orient=tk.VERTICAL, command=self.risk_text.yview)
        self.risk_text.configure(yscrollcommand=risk_scrollbar.set)
        
        self.risk_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        risk_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
    def add_asset_advanced(self):
        """Adiciona novo ativo com interface avançada"""
        dialog = AdvancedAssetDialog(self.root)
        if dialog.result:
            asset_data = dialog.result
            self.portfolio_data.append(asset_data)
            self.update_portfolio_display()
            
    def edit_selected_asset(self):
        """Edita ativo selecionado"""
        selection = self.portfolio_tree.selection()
        if not selection:
            messagebox.showwarning("Aviso", "Selecione um ativo para editar!")
            return
            
        item = selection[0]
        index = self.portfolio_tree.index(item)
        
        if index < len(self.portfolio_data):
            current_data = self.portfolio_data[index]
            dialog = AdvancedAssetDialog(self.root, current_data)
            if dialog.result:
                self.portfolio_data[index] = dialog.result
                self.update_portfolio_display()
                
    def remove_selected_asset(self):
        """Remove ativo selecionado"""
        selection = self.portfolio_tree.selection()
        if not selection:
            messagebox.showwarning("Aviso", "Selecione um ativo para remover!")
            return
            
        if messagebox.askyesno("Confirmar", "Deseja remover o ativo selecionado?"):
            item = selection[0]
            index = self.portfolio_tree.index(item)
            
            if index < len(self.portfolio_data):
                del self.portfolio_data[index]
                self.update_portfolio_display()
                
    def rebalance_portfolio(self):
        """Rebalanceia carteira com pesos iguais"""
        if not self.portfolio_data:
            messagebox.showwarning("Aviso", "Adicione ativos à carteira primeiro!")
            return
            
        equal_weight = 100.0 / len(self.portfolio_data)
        for asset in self.portfolio_data:
            asset['weight'] = equal_weight
            
        self.update_portfolio_display()
        messagebox.showinfo("Sucesso", "Carteira rebalanceada com pesos iguais!")
        
    def normalize_weights(self):
        """Normaliza pesos para somar 100%"""
        if not self.portfolio_data:
            return
            
        total_weight = sum(asset['weight'] for asset in self.portfolio_data)
        if total_weight == 0:
            messagebox.showwarning("Aviso", "Soma dos pesos é zero!")
            return
            
        for asset in self.portfolio_data:
            asset['weight'] = (asset['weight'] / total_weight) * 100
            
        self.update_portfolio_display()
        messagebox.showinfo("Sucesso", "Pesos normalizados para 100%!")
        
    def update_portfolio_display(self):
        """Atualiza exibição da carteira"""
        # Limpa treeview
        for item in self.portfolio_tree.get_children():
            self.portfolio_tree.delete(item)
            
        # Adiciona itens
        total_weight = 0
        total_value = 0
        
        for asset in self.portfolio_data:
            weight = asset['weight']
            value = float(self.initial_investment.get() or 0) * weight / 100
            
            self.portfolio_tree.insert('', 'end', values=(
                asset['symbol'],
                f"{weight:.2f}",
                f"{value:,.2f}",
                asset['sector'],
                asset['risk_level']
            ))
            
            total_weight += weight
            total_value += value
            
        # Atualiza informações
        self.total_weight_var.set(f"Total: {total_weight:.1f}%")
        self.total_value_var.set(f"Valor Total: R$ {total_value:,.2f}")
        self.num_assets_var.set(f"Ativos: {len(self.portfolio_data)}")
        
        # Valida pesos
        if abs(total_weight - 100) > 0.1:
            self.total_weight_var.set(f"Total: {total_weight:.1f}% ⚠️")
            
    def validate_parameters(self, event=None):
        """Valida parâmetros em tempo real"""
        try:
            num_sims = int(self.num_simulations.get() or 0)
            horizon = int(self.time_horizon.get() or 0)
            investment = float(self.initial_investment.get() or 0)
            
            status = "Parâmetros válidos ✅"
            
            if num_sims <= 0:
                status = "Número de simulações deve ser > 0 ❌"
            elif horizon <= 0:
                status = "Horizonte deve ser > 0 ❌"
            elif investment <= 0:
                status = "Investimento deve ser > 0 ❌"
            elif num_sims > 50000:
                status = "Muitas simulações podem ser lentas ⚠️"
                
            self.status_var.set(status)
            
        except ValueError:
            self.status_var.set("Parâmetros inválidos ❌")
            
    def save_portfolio(self):
        """Salva carteira em arquivo JSON"""
        if not self.portfolio_data:
            messagebox.showwarning("Aviso", "Nenhuma carteira para salvar!")
            return
            
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("Arquivos JSON", "*.json"), ("Todos os arquivos", "*.*")]
        )
        
        if filename:
            try:
                portfolio_config = {
                    'portfolio_data': self.portfolio_data,
                    'parameters': {
                        'num_simulations': self.num_simulations.get(),
                        'time_horizon': self.time_horizon.get(),
                        'initial_investment': self.initial_investment.get()
                    },
                    'created_date': datetime.now().isoformat()
                }
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(portfolio_config, f, indent=2, ensure_ascii=False)
                    
                messagebox.showinfo("Sucesso", f"Carteira salva em: {filename}")
            except Exception as e:
                messagebox.showerror("Erro", f"Erro ao salvar: {e}")
                
    def load_portfolio(self):
        """Carrega carteira de arquivo JSON"""
        filename = filedialog.askopenfilename(
            filetypes=[("Arquivos JSON", "*.json"), ("Todos os arquivos", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'r', encoding='utf-8') as f:
                    portfolio_config = json.load(f)
                    
                self.portfolio_data = portfolio_config.get('portfolio_data', [])
                
                # Carrega parâmetros se disponíveis
                params = portfolio_config.get('parameters', {})
                if 'num_simulations' in params:
                    self.num_simulations.set(params['num_simulations'])
                if 'time_horizon' in params:
                    self.time_horizon.set(params['time_horizon'])
                if 'initial_investment' in params:
                    self.initial_investment.set(params['initial_investment'])
                    
                self.update_portfolio_display()
                messagebox.showinfo("Sucesso", f"Carteira carregada de: {filename}")
                
            except Exception as e:
                messagebox.showerror("Erro", f"Erro ao carregar: {e}")
                
    def import_from_csv(self):
        """Importa carteira de arquivo CSV"""
        filename = filedialog.askopenfilename(
            filetypes=[("Arquivos CSV", "*.csv"), ("Todos os arquivos", "*.*")]
        )
        
        if filename:
            try:
                df = pd.read_csv(filename)
                required_columns = ['symbol', 'weight']
                
                if not all(col in df.columns for col in required_columns):
                    messagebox.showerror("Erro", "CSV deve conter colunas: symbol, weight")
                    return
                    
                self.portfolio_data = []
                for _, row in df.iterrows():
                    asset_data = {
                        'symbol': str(row['symbol']).upper(),
                        'weight': float(row['weight']),
                        'sector': str(row.get('sector', 'Não especificado')),
                        'risk_level': str(row.get('risk_level', 'Médio'))
                    }
                    self.portfolio_data.append(asset_data)
                    
                self.update_portfolio_display()
                messagebox.showinfo("Sucesso", f"Carteira importada de: {filename}")
                
            except Exception as e:
                messagebox.showerror("Erro", f"Erro ao importar: {e}")
                
    def export_to_csv(self):
        """Exporta carteira para arquivo CSV"""
        if not self.portfolio_data:
            messagebox.showwarning("Aviso", "Nenhuma carteira para exportar!")
            return
            
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("Arquivos CSV", "*.csv"), ("Todos os arquivos", "*.*")]
        )
        
        if filename:
            try:
                df = pd.DataFrame(self.portfolio_data)
                df.to_csv(filename, index=False, encoding='utf-8')
                messagebox.showinfo("Sucesso", f"Carteira exportada para: {filename}")
            except Exception as e:
                messagebox.showerror("Erro", f"Erro ao exportar: {e}")
                
    def load_default_portfolio(self):
        """Carrega carteira padrão"""
        default_assets = [
            {'symbol': 'PETR4.SA', 'weight': 20.0, 'sector': 'Petróleo e Gás', 'risk_level': 'Alto'},
            {'symbol': 'VALE3.SA', 'weight': 20.0, 'sector': 'Mineração', 'risk_level': 'Alto'},
            {'symbol': 'ITUB4.SA', 'weight': 20.0, 'sector': 'Bancos', 'risk_level': 'Médio'},
            {'symbol': 'BBDC4.SA', 'weight': 20.0, 'sector': 'Bancos', 'risk_level': 'Médio'},
            {'symbol': 'ABEV3.SA', 'weight': 20.0, 'sector': 'Bebidas', 'risk_level': 'Baixo'}
        ]
        
        self.portfolio_data = default_assets
        self.update_portfolio_display()
        
    def get_portfolio_config(self):
        """Obtém configuração atual da carteira"""
        assets = [asset['symbol'] for asset in self.portfolio_data]
        weights = [asset['weight'] / 100 for asset in self.portfolio_data]  # Converte para decimal
        return assets, weights
        
    def quick_analysis(self):
        """Executa análise rápida da carteira"""
        if not self.portfolio_data:
            messagebox.showwarning("Aviso", "Adicione ativos à carteira primeiro!")
            return
            
        # Análise básica sem simulação completa
        self.analysis_text.delete(1.0, tk.END)
        
        analysis = f"""🔍 ANÁLISE RÁPIDA DA CARTEIRA
{"="*50}

📊 COMPOSIÇÃO:
"""
        
        total_weight = sum(asset['weight'] for asset in self.portfolio_data)
        
        for asset in self.portfolio_data:
            analysis += f"  {asset['symbol']}: {asset['weight']:.1f}% ({asset['sector']})\n"
            
        analysis += f"\n📈 ESTATÍSTICAS:\n"
        analysis += f"  Total de Ativos: {len(self.portfolio_data)}\n"
        analysis += f"  Soma dos Pesos: {total_weight:.1f}%\n"
        
        # Análise por setor
        sectors = {}
        for asset in self.portfolio_data:
            sector = asset['sector']
            if sector in sectors:
                sectors[sector] += asset['weight']
            else:
                sectors[sector] = asset['weight']
                
        analysis += f"\n🏢 DISTRIBUIÇÃO POR SETOR:\n"
        for sector, weight in sectors.items():
            analysis += f"  {sector}: {weight:.1f}%\n"
            
        # Análise de risco
        risk_levels = {'Baixo': 0, 'Médio': 0, 'Alto': 0}
        for asset in self.portfolio_data:
            risk = asset['risk_level']
            if risk in risk_levels:
                risk_levels[risk] += asset['weight']
                
        analysis += f"\n⚠️ DISTRIBUIÇÃO DE RISCO:\n"
        for risk, weight in risk_levels.items():
            if weight > 0:
                analysis += f"  {risk}: {weight:.1f}%\n"
                
        # Recomendações
        analysis += f"\n💡 RECOMENDAÇÕES:\n"
        
        if abs(total_weight - 100) > 0.1:
            analysis += f"  ⚠️ Normalizar pesos (atual: {total_weight:.1f}%)\n"
            
        if len(self.portfolio_data) < 3:
            analysis += f"  📈 Considere diversificar mais (mín. 3-5 ativos)\n"
            
        if risk_levels['Alto'] > 50:
            analysis += f"  🛡️ Carteira com alto risco ({risk_levels['Alto']:.1f}%)\n"
            
        if len(sectors) == 1:
            analysis += f"  🏢 Diversificar entre setores\n"
            
        self.analysis_text.insert(tk.END, analysis)
        self.notebook.select(2)  # Seleciona aba de análise
        
    def run_simulation(self):
        """Executa simulação com validações avançadas"""
        if self.simulation_running:
            messagebox.showwarning("Aviso", "Simulação já está em execução!")
            return
            
        # Validações
        if not self.portfolio_data:
            messagebox.showerror("Erro", "Adicione ativos à carteira primeiro!")
            return
            
        try:
            num_sims = int(self.num_simulations.get())
            horizon = int(self.time_horizon.get())
            investment = float(self.initial_investment.get())
            
            if num_sims <= 0 or horizon <= 0 or investment <= 0:
                raise ValueError("Valores devem ser positivos")
                
        except ValueError as e:
            messagebox.showerror("Erro", f"Parâmetros inválidos: {e}")
            return
            
        assets, weights = self.get_portfolio_config()
        
        if abs(sum(weights) - 1.0) > 0.01:
            if messagebox.askyesno("Aviso", 
                                  f"Soma dos pesos é {sum(weights)*100:.1f}%. Normalizar automaticamente?"):
                self.normalize_weights()
                assets, weights = self.get_portfolio_config()
            else:
                return
                
        # Configura seed se especificado
        if self.random_seed.get():
            try:
                np.random.seed(int(self.random_seed.get()))
            except ValueError:
                pass
                
        # Inicia simulação
        self.simulation_running = True
        self.progress.start()
        self.status_var.set("Executando simulação...")
        
        thread = threading.Thread(target=self._run_simulation_thread, 
                                 args=(assets, weights, num_sims, horizon, investment))
        thread.daemon = True
        thread.start()
        
    def _run_simulation_thread(self, assets, weights, num_sims, horizon, investment):
        """Thread da simulação"""
        try:
            self.analyzer = TestPortfolioAnalyzer()
            self.analyzer.create_sample_data(assets)
            self.analyzer.weights = np.array(weights)
            
            self.analyzer.monte_carlo_simulation(
                num_simulations=num_sims,
                time_horizon=horizon,
                initial_investment=investment
            )
            
            self.root.after(0, self._simulation_completed)
            
        except Exception as e:
            self.root.after(0, lambda: self._simulation_error(str(e)))
            
    def _simulation_completed(self):
        """Callback quando simulação completa"""
        self.simulation_running = False
        self.progress.stop()
        self.status_var.set("Simulação concluída! ✅")
        
        self.update_all_results()
        messagebox.showinfo("Sucesso", "Simulação concluída com sucesso!")
        
    def _simulation_error(self, error_msg):
        """Callback quando erro na simulação"""
        self.simulation_running = False
        self.progress.stop()
        self.status_var.set("Erro na simulação ❌")
        messagebox.showerror("Erro", f"Erro na simulação: {error_msg}")
        
    def update_all_results(self):
        """Atualiza todos os resultados"""
        if not self.analyzer or self.analyzer.simulation_results is None:
            return
            
        self.update_report()
        self.update_charts()
        self.update_detailed_analysis()
        self.update_risk_analysis()
        
    def update_report(self):
        """Atualiza relatório básico"""
        if not self.analyzer or self.analyzer.simulation_results is None:
            return
        
        # Limpa texto atual
        self.report_text.delete(1.0, tk.END)
        
        # Calcula métricas - CORRIGIDO
        results = self.analyzer.simulation_results
        final_values = results.final_values
        initial_value = results.simulation_paths[0, 0]
        total_returns = results.returns
        
        # Gera relatório
        report = f"""📊 RELATÓRIO AVANÇADO DE ANÁLISE DE RISCO DA CARTEIRA
🎲 Simulação Monte Carlo
{"="*60}

💰 RESULTADOS FINANCEIROS:
  Valor Inicial: R$ {initial_value:,.2f}
  Valor Final Médio: R$ {final_values.mean():,.2f}
  Retorno Médio: {total_returns.mean():.2f}%
  Volatilidade: {total_returns.std():.2f}%
  Sharpe Ratio: {(total_returns.mean() / total_returns.std()) if total_returns.std() > 0 else 0:.3f}

⚠️ ANÁLISE DE RISCOS:
  Probabilidade de Perda: {(total_returns < 0).mean() * 100:.1f}%
  VaR 95%: {np.percentile(total_returns, 5):.2f}%
  CVaR 95%: {total_returns[total_returns <= np.percentile(total_returns, 5)].mean():.2f}%
  Pior Cenário: {total_returns.min():.2f}%
  Melhor Cenário: {total_returns.max():.2f}%
  Máximo Drawdown: {((final_values.min() / initial_value - 1) * 100):.2f}%

📈 DISTRIBUIÇÃO DE PERCENTIS:
  5%: {np.percentile(total_returns, 5):.2f}%
  25%: {np.percentile(total_returns, 25):.2f}%
  50%: {np.percentile(total_returns, 50):.2f}%
  75%: {np.percentile(total_returns, 75):.2f}%
  95%: {np.percentile(total_returns, 95):.2f}%

💼 COMPOSIÇÃO DA CARTEIRA:"""
        
        # Adiciona informações da carteira
        total_weight = 0
        for asset_data in self.portfolio_data:
            weight = asset_data['weight']
            total_weight += weight
            report += f"\n  {asset_data['symbol']}: {weight*100:.1f}% - Setor: {asset_data.get('sector', 'N/A')}"

        report += f"\n\n🎯 PARÂMETROS DA SIMULAÇÃO:\n"
        report += f"  Número de Simulações: {len(final_values):,}\n"
        report += f"  Horizonte Temporal: {results.simulation_paths.shape[1]-1} dias\n"
        report += f"  Investimento Inicial: R$ {initial_value:,.2f}\n"
        report += f"  Total de Pesos: {total_weight*100:.1f}%\n"
        report += f"  Data da Simulação: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n"
        
        self.report_text.insert(tk.END, report)
        
    def update_charts(self):
        """Atualiza gráficos"""
        if not self.analyzer or self.analyzer.simulation_results is None:
            return
            
        # Limpa frame anterior
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
            
        # Cria figura com subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('📊 Análise Avançada da Carteira Monte Carlo', fontsize=14, fontweight='bold')
        
        # Dados - CORRIGIDO
        results = self.analyzer.simulation_results
        simulation_paths = results.simulation_paths
        final_values = results.final_values
        initial_value = simulation_paths[0, 0]
        total_returns = results.returns
        
        # Gráfico 1: Evolução da carteira
        days = range(simulation_paths.shape[1])
        percentiles = [5, 25, 50, 75, 95]
        colors = ['red', 'orange', 'blue', 'orange', 'red']
        
        for i, p in enumerate(percentiles):
            values = np.percentile(simulation_paths, p, axis=0)
            ax1.plot(days, values, color=colors[i], alpha=0.7, 
                    label=f'Percentil {p}%', linewidth=2 if p == 50 else 1)
        
        ax1.set_title('Evolução do Valor da Carteira')
        ax1.set_xlabel('Dias')
        ax1.set_ylabel('Valor (R$)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Distribuição dos retornos
        ax2.hist(total_returns, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.axvline(total_returns.mean(), color='red', linestyle='--', 
                   label=f'Média: {total_returns.mean():.1f}%')
        ax2.axvline(np.percentile(total_returns, 5), color='orange', linestyle='--',
                   label=f'VaR 95%: {np.percentile(total_returns, 5):.1f}%')
        ax2.set_title('Distribuição dos Retornos Finais')
        ax2.set_xlabel('Retorno (%)')
        ax2.set_ylabel('Frequência')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Gráfico 3: Box plot dos retornos
        ax3.boxplot(total_returns, vert=True)
        ax3.set_title('Box Plot dos Retornos')
        ax3.set_ylabel('Retorno (%)')
        ax3.grid(True, alpha=0.3)
        
        # Gráfico 4: VaR por horizonte temporal - CORRIGIDO
        var_5_timeline = []
        for day in range(1, min(simulation_paths.shape[1], 50)):
            day_returns = (simulation_paths[:, day] / initial_value - 1) * 100
            var_5_timeline.append(np.percentile(day_returns, 5))
        
        ax4.plot(range(1, len(var_5_timeline) + 1), var_5_timeline, 
                color='red', linewidth=2, marker='o', markersize=3)
        ax4.set_title('VaR 95% por Horizonte Temporal')
        ax4.set_xlabel('Dias')
        ax4.set_ylabel('VaR 95% (%)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Adiciona ao frame
        canvas = FigureCanvasTkAgg(fig, self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def update_detailed_analysis(self):
        """Atualiza análise detalhada"""
        if not self.analyzer or self.analyzer.simulation_results is None:
            return
        
        # Limpa texto atual
        self.analysis_text.delete(1.0, tk.END)
        
        # Calcula métricas avançadas - CORRIGIDO
        results = self.analyzer.simulation_results
        final_values = results.final_values
        initial_value = results.simulation_paths[0, 0]
        total_returns = results.returns

        # Análise detalhada
        analysis = f"""🔍 ANÁLISE DETALHADA DA CARTEIRA
{"="*50}

📊 ESTATÍSTICAS DESCRITIVAS:
  Média: {total_returns.mean():.3f}%
  Mediana: {np.median(total_returns):.3f}%
  Desvio Padrão: {total_returns.std():.3f}%
  Assimetria: {pd.Series(total_returns).skew():.3f}
  Curtose: {pd.Series(total_returns).kurtosis():.3f}
  Coeficiente de Variação: {(total_returns.std() / abs(total_returns.mean())):.3f}

💹 MÉTRICAS DE PERFORMANCE:
  Sharpe Ratio: {(total_returns.mean() / total_returns.std()) if total_returns.std() > 0 else 0:.3f}
  Sortino Ratio: {(total_returns.mean() / total_returns[total_returns < 0].std()) if len(total_returns[total_returns < 0]) > 0 else 0:.3f}
  Calmar Ratio: {(total_returns.mean() / abs(total_returns.min())) if total_returns.min() != 0 else 0:.3f}

🎯 ANÁLISE DE CENÁRIOS:
  Cenário Otimista (95%): {np.percentile(total_returns, 95):.2f}%
  Cenário Provável (50%): {np.percentile(total_returns, 50):.2f}%
  Cenário Pessimista (5%): {np.percentile(total_returns, 5):.2f}%

📈 DISTRIBUIÇÃO POR QUARTIS:
  Q1 (25%): {np.percentile(total_returns, 25):.2f}%
  Q2 (50%): {np.percentile(total_returns, 50):.2f}%
  Q3 (75%): {np.percentile(total_returns, 75):.2f}%
  IQR: {np.percentile(total_returns, 75) - np.percentile(total_returns, 25):.2f}%

🔢 ANÁLISE DE CONCENTRAÇÃO:
  Número de Ativos: {len(self.portfolio_data)}
  Peso Médio por Ativo: {(1/len(self.portfolio_data)*100) if self.portfolio_data else 0:.1f}%
  Maior Peso Individual: {max([asset['weight'] for asset in self.portfolio_data])*100 if self.portfolio_data else 0:.1f}%
  Menor Peso Individual: {min([asset['weight'] for asset in self.portfolio_data])*100 if self.portfolio_data else 0:.1f}%

🎲 VALUE AT RISK (VaR):
  VaR 99%: {np.percentile(total_returns, 1):.2f}%
  VaR 95%: {np.percentile(total_returns, 5):.2f}%
  VaR 90%: {np.percentile(total_returns, 10):.2f}%

💥 CONDITIONAL VALUE AT RISK (CVaR):
  CVaR 99%: {total_returns[total_returns <= np.percentile(total_returns, 1)].mean():.2f}%
  CVaR 95%: {total_returns[total_returns <= np.percentile(total_returns, 5)].mean():.2f}%
  CVaR 90%: {total_returns[total_returns <= np.percentile(total_returns, 10)].mean():.2f}%

📉 ANÁLISE DE DRAWDOWN:
  Máximo Drawdown: {((final_values.min() / initial_value - 1) * 100):.2f}%
  Drawdown Médio: {((final_values.mean() / initial_value - 1) * 100):.2f}%
  Percentil 5% Drawdown: {((np.percentile(final_values, 5) / initial_value - 1) * 100):.2f}%

🎯 PROBABILIDADES DE RISCO:
  Prob. Perda > 0%: {(total_returns < 0).mean() * 100:.1f}%
  Prob. Perda > 5%: {(total_returns < -5).mean() * 100:.1f}%
  Prob. Perda > 10%: {(total_returns < -10).mean() * 100:.1f}%
  Prob. Perda > 20%: {(total_returns < -20).mean() * 100:.1f}%

📊 MÉTRICAS DE VOLATILIDADE:
  Volatilidade Anual: {total_returns.std() * np.sqrt(252):.2f}%
  Volatilidade Mensal: {total_returns.std() * np.sqrt(21):.2f}%
  Volatilidade Semanal: {total_returns.std() * np.sqrt(5):.2f}%
  Volatilidade Diária: {total_returns.std():.2f}%

🔍 ANÁLISE DE EXTREMOS:
  Retorno Mínimo: {total_returns.min():.2f}%
  Retorno Máximo: {total_returns.max():.2f}%
  Amplitude: {total_returns.max() - total_returns.min():.2f}%
  Desvio Absoluto Médio: {np.mean(np.abs(total_returns - total_returns.mean())):.2f}%

⚖️ CLASSIFICAÇÃO DE RISCO:"""
    
        # Classificação de risco
        volatility = total_returns.std()
        if volatility < 5:
            risk_class = "BAIXO 🟢"
        elif volatility < 10:
            risk_class = "MODERADO 🟡"
        elif volatility < 20:
            risk_class = "ALTO 🟠"
        else:
            risk_class = "MUITO ALTO 🔴"

        analysis += f"\n  Nível de Risco: {risk_class}\n"
        analysis += f"  Volatilidade: {volatility:.2f}%\n"
        
        # Recomendações
        analysis += "\n💡 RECOMENDAÇÕES:\n"
        if volatility > 15:
            analysis += "  • Considere diversificar mais a carteira\n"
            analysis += "  • Avalie reduzir exposição a ativos de alto risco\n"
        if (total_returns < 0).mean() > 0.3:
            analysis += "  • Alta probabilidade de perda - revise estratégia\n"
        if len(self.portfolio_data) < 5:
            analysis += "  • Considere adicionar mais ativos para diversificação\n"

        self.analysis_text.insert(tk.END, analysis)
        
    def update_risk_analysis(self):
        """Atualiza análise de risco"""
        if not self.analyzer or self.analyzer.simulation_results is None:
            return
        
        # Limpa texto atual
        self.risk_text.delete(1.0, tk.END)
        
        # Calcula métricas de risco - CORRIGIDO
        results = self.analyzer.simulation_results
        final_values = results.final_values
        initial_value = results.simulation_paths[0, 0]
        total_returns = results.returns
        
        # Análise de risco
        risk_analysis = f"""⚠️ ANÁLISE COMPLETA DE RISCO
{"="*50}

🎲 VALUE AT RISK (VaR):
  VaR 99%: {np.percentile(total_returns, 1):.2f}%
  VaR 95%: {np.percentile(total_returns, 5):.2f}%
  VaR 90%: {np.percentile(total_returns, 10):.2f}%

💥 CONDITIONAL VALUE AT RISK (CVaR):
  CVaR 99%: {total_returns[total_returns <= np.percentile(total_returns, 1)].mean():.2f}%
  CVaR 95%: {total_returns[total_returns <= np.percentile(total_returns, 5)].mean():.2f}%
  CVaR 90%: {total_returns[total_returns <= np.percentile(total_returns, 10)].mean():.2f}%

📉 ANÁLISE DE DRAWDOWN:
  Máximo Drawdown: {((final_values.min() / initial_value - 1) * 100):.2f}%
  Drawdown Médio: {((final_values.mean() / initial_value - 1) * 100):.2f}%
  Percentil 5% Drawdown: {((np.percentile(final_values, 5) / initial_value - 1) * 100):.2f}%

🎯 PROBABILIDADES DE RISCO:
  Prob. Perda > 0%: {(total_returns < 0).mean() * 100:.1f}%
  Prob. Perda > 5%: {(total_returns < -5).mean() * 100:.1f}%
  Prob. Perda > 10%: {(total_returns < -10).mean() * 100:.1f}%
  Prob. Perda > 20%: {(total_returns < -20).mean() * 100:.1f}%

📊 MÉTRICAS DE VOLATILIDADE:
  Volatilidade Anual: {total_returns.std() * np.sqrt(252):.2f}%
  Volatilidade Mensal: {total_returns.std() * np.sqrt(21):.2f}%
  Volatilidade Semanal: {total_returns.std() * np.sqrt(5):.2f}%
  Volatilidade Diária: {total_returns.std():.2f}%

🔍 ANÁLISE DE EXTREMOS:
  Retorno Mínimo: {total_returns.min():.2f}%
  Retorno Máximo: {total_returns.max():.2f}%
  Amplitude: {total_returns.max() - total_returns.min():.2f}%
  Desvio Absoluto Médio: {np.mean(np.abs(total_returns - total_returns.mean())):.2f}%

⚖️ CLASSIFICAÇÃO DE RISCO:"""
        
        # Classificação de risco baseada na volatilidade
        volatility = total_returns.std()
        if volatility < 5:
            risk_class = "BAIXO 🟢"
        elif volatility < 10:
            risk_class = "MODERADO 🟡"
        elif volatility < 20:
            risk_class = "ALTO 🟠"
        else:
            risk_class = "MUITO ALTO 🔴"
            
        risk_analysis += f"\n  Nível de Risco: {risk_class}\n"
        risk_analysis += f"  Volatilidade: {volatility:.2f}%\n"
        
        # Recomendações
        risk_analysis += "\n💡 RECOMENDAÇÕES:\n"
        if volatility > 15:
            risk_analysis += "  • Considere diversificar mais a carteira\n"
            risk_analysis += "  • Avalie reduzir exposição a ativos de alto risco\n"
        if (total_returns < 0).mean() > 0.3:
            risk_analysis += "  • Alta probabilidade de perda - revise estratégia\n"
        if len(self.portfolio_data) < 5:
            risk_analysis += "  • Considere adicionar mais ativos para diversificação\n"
            
        self.risk_text.insert(tk.END, risk_analysis)

    def compare_portfolios(self):
        """Abre janela de comparação"""
        AdvancedComparisonWindow(self.root, self)
        
    def save_report(self):
        """Salva relatório"""
        # ... (código similar ao anterior)
        pass
        
    def save_charts(self):
        """Salva gráficos"""
        # ... (código similar ao anterior)
        pass
        
    def export_simulation_data(self):
        """Exporta dados da simulação"""
        if not self.analyzer:
            messagebox.showwarning("Aviso", "Execute uma simulação primeiro!")
            return
            
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("Arquivos CSV", "*.csv"), ("Todos os arquivos", "*.*")]
        )
        
    filename = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("Arquivos CSV", "*.csv"), ("Todos os arquivos", "*.*")]
    )
    
    if filename:
        try:
            # Exporta resultados da simulação - CORRIGIDO
            results = self.analyzer.simulation_results
            df = pd.DataFrame(results.simulation_paths)
            df.to_csv(filename, index=False)
            messagebox.showinfo("Sucesso", f"Dados exportados para: {filename}")
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao exportar: {e}")

class AdvancedAssetDialog:
    """Dialog avançado para adicionar/editar ativos"""
    def __init__(self, parent, asset_data=None):
        self.result = None
        self.asset_data = asset_data or {}
        
        # Cria janela
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Configurar Ativo" if asset_data else "Adicionar Ativo")
        self.dialog.geometry("400x300")
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        # Centraliza janela
        self.dialog.geometry("+%d+%d" % (parent.winfo_rootx() + 50, parent.winfo_rooty() + 50))
        
        self.create_widgets()
        
    def create_widgets(self):
        """Cria widgets do dialog"""
        main_frame = ttk.Frame(self.dialog, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Código do ativo
        ttk.Label(main_frame, text="Código do Ativo:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.symbol_var = tk.StringVar(value=self.asset_data.get('symbol', ''))
        symbol_entry = ttk.Entry(main_frame, textvariable=self.symbol_var, width=20)
        symbol_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=5, padx=(10, 0))
        
        # Peso
        ttk.Label(main_frame, text="Peso (%):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.weight_var = tk.StringVar(value=str(self.asset_data.get('weight', 10.0)))
        weight_entry = ttk.Entry(main_frame, textvariable=self.weight_var, width=20)
        weight_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=5, padx=(10, 0))
        
        # Setor
        ttk.Label(main_frame, text="Setor:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.sector_var = tk.StringVar(value=self.asset_data.get('sector', ''))
        sector_combo = ttk.Combobox(main_frame, textvariable=self.sector_var, width=18)
        sector_combo['values'] = (
            'Bancos', 'Petróleo e Gás', 'Mineração', 'Bebidas', 'Varejo',
            'Telecomunicações', 'Energia Elétrica', 'Siderurgia', 'Papel e Celulose',
            'Tecnologia', 'Saúde', 'Educação', 'Logística', 'Construção Civil'
        )
        sector_combo.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=5, padx=(10, 0))
        
        # Nível de risco
        ttk.Label(main_frame, text="Nível de Risco:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.risk_var = tk.StringVar(value=self.asset_data.get('risk_level', 'Médio'))
        risk_combo = ttk.Combobox(main_frame, textvariable=self.risk_var, width=18, state="readonly")
        risk_combo['values'] = ('Baixo', 'Médio', 'Alto')
        risk_combo.grid(row=3, column=1, sticky=(tk.W, tk.E), pady=5, padx=(10, 0))
        
        # Frame para validação
        validation_frame = ttk.LabelFrame(main_frame, text="Validação", padding="10")
        validation_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(20, 10))
        
        self.validation_var = tk.StringVar(value="Preencha os campos")
        ttk.Label(validation_frame, textvariable=self.validation_var).pack()
        
        # Botões
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=5, column=0, columnspan=2, pady=(20, 0))
        
        ttk.Button(button_frame, text="OK", command=self.ok_clicked).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(button_frame, text="Cancelar", command=self.cancel_clicked).grid(row=0, column=1)
        
        # Configuração de grid
        main_frame.columnconfigure(1, weight=1)
        
        # Bind para validação em tempo real
        symbol_entry.bind('<KeyRelease>', self.validate_input)
        weight_entry.bind('<KeyRelease>', self.validate_input)
        sector_combo.bind('<KeyRelease>', self.validate_input)
        
        # Foco inicial
        symbol_entry.focus()
        
    def validate_input(self, event=None):
        """Valida entrada em tempo real"""
        symbol = self.symbol_var.get().strip()
        weight_str = self.weight_var.get().strip()
        sector = self.sector_var.get().strip()
        
        if not symbol:
            self.validation_var.set("❌ Digite o código do ativo")
            return False
            
        try:
            weight = float(weight_str)
            if weight <= 0 or weight > 100:
                self.validation_var.set("❌ Peso deve estar entre 0 e 100")
                return False
        except ValueError:
            self.validation_var.set("❌ Peso deve ser um número")
            return False
            
        if not sector:
            self.validation_var.set("❌ Selecione o setor")
            return False
            
        self.validation_var.set("✅ Dados válidos")
        return True
        
    def ok_clicked(self):
        """Confirma dados"""
        if not self.validate_input():
            return
            
        try:
            self.result = {
                'symbol': self.symbol_var.get().strip().upper(),
                'weight': float(self.weight_var.get()),
                'sector': self.sector_var.get().strip(),
                'risk_level': self.risk_var.get()
            }
            self.dialog.destroy()
        except ValueError:
            messagebox.showerror("Erro", "Dados inválidos!")
            
    def cancel_clicked(self):
        """Cancela operação"""
        self.dialog.destroy()

class AdvancedComparisonWindow:
    """Janela avançada para comparação de carteiras"""
    def __init__(self, parent, main_app):
        self.main_app = main_app
        
        self.window = tk.Toplevel(parent)
        self.window.title("📊 Comparação Avançada de Carteiras")
        self.window.geometry("1000x700")
        self.window.transient(parent)
        
        # Interface para comparação avançada
        # ... (implementação detalhada)
        
def main():
    """Função principal"""
    root = tk.Tk()
    app = AdvancedPortfolioSimulatorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()