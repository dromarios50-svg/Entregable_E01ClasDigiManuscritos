import tkinter as tk
from tkinter import ttk, messagebox
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
import pandas as pd

# --- CLASE DE LA RED NEURONAL (CNN) ---
class RedMantenimiento(nn.Module):
    def __init__(self):
        super(RedMantenimiento, self).__init__()
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 10)
        )
    def forward(self, x):
        return self.cnn_layers(x)

# 3. CLASE PRINCIPAL DE LA INTERFAZ GRAFICA lo que el usuario ve ---
class AppMantenimiento:
    def __init__(self, root):
        self.root = root
        self.root.title("TecnoForms - Gestión de Scoops v1.0")
        self.root.geometry("600x700")
        self.root.configure(bg="#f4f4f9")

        # Inicialización de modelos (Lógica del usuario)
        self.modelo_nn = RedMantenimiento()
        self.configurar_estilos()
        self.crear_widgets()

    def configurar_estilos(self):
        style = ttk.Style()
        style.configure("TButton", font=("Arial", 10, "bold"), padding=10)
        style.configure("Header.TLabel", font=("Arial", 14, "bold"), background="#f4f4f9", foreground="#333")

# 4.Creacion de paneles botones,Título Principal con ajuste automático
    def crear_widgets(self):
        self.titulo = tk.Label(
            self.root, 
            text="Trabajo Final: GESTIÓN DE MANTENIMIENTO\n(Clasificación Dígitos Manuscritos)", 
            font=("Arial", 14, "bold"), 
            bg="#2c3e50", 
            fg="white", 
            pady=20,
            justify="center",
            # wraplength permite que el texto baje si el ancho es menor a 550 píxeles
            wraplength=550 
        )
        self.titulo.pack(fill="x")
        # Contenedor de Botones (Menú)
        frame_botones = tk.Frame(self.root, bg="#f4f4f9", pady=20)
        frame_botones.pack()

        btn_config = {"width": 30, "font": ("Arial", 11, "bold"), "fg": "white", "cursor": "hand2"}

        tk.Button(frame_botones, text="1. 📊 Analizar Estado de Flota", bg="#27ae60", command=self.ejecutar_kmeans, **btn_config).pack(pady=5)
        tk.Button(frame_botones, text="2. 📉 Predecir Desgaste (2500h)", bg="#2980b9", command=self.ejecutar_regresion, **btn_config).pack(pady=5)
        tk.Button(frame_botones, text="3. 👁️ Cargar Dataset MNIST", bg="#8e44ad", command=self.cargar_mnist, **btn_config).pack(pady=5)
        tk.Button(frame_botones, text="4. 📋 Ver Etiquetas (Top 7)", bg="#d35400", command=self.ver_etiquetas, **btn_config).pack(pady=5)
        tk.Button(frame_botones, text="❌ Salir del Sistema", bg="#c0392b", command=self.root.quit, **btn_config).pack(pady=20)

        # Panel de Resultados (Labels)
        self.frame_resultados = tk.LabelFrame(self.root, text=" Panel de Resultados Visuales ", font=("Arial", 10, "bold"), bg="white", padx=20, pady=20)
        self.frame_resultados.pack(fill="both", expand=True, padx=30, pady=10)

        self.lbl_info = tk.Label(self.frame_resultados, text="Seleccione una operación para comenzar...", font=("Courier New", 10), bg="white", justify="left", anchor="nw")
        self.lbl_info.pack(fill="both", expand=True)

    # 5 FUNCIONES DE LÓGICA ---
    def ejecutar_kmeans(self):
        datos_fallas = [[90, 30], [95, 28], [50, 60], [55, 62], [92, 25]]
        nombres_scoops = ["Scoop-01", "Scoop-02", "Scoop-03", "Scoop-04", "Scoop-05"]
        kmeans = KMeans(n_clusters=2, n_init=10).fit(datos_fallas)
        
        res = "ANÁLISIS DE SALUD (K-Means)\n" + "="*30 + "\n"
        res += f"{'EQUIPO':<12} | {'ESTADO':<10}\n" + "-"*30 + "\n"
        for i, nombre in enumerate(nombres_scoops):
            estado = "⚠️ CRÍTICO Generar OT en SAP" if kmeans.labels_[i] == 0 else "✅ NORMAL"
            res += f"{nombre:<12} | {estado}\n"
        self.lbl_info.config(text=res, fg="#2c3e50")

    def ejecutar_regresion(self):
        horas = [[1000], [2000], [3000], [4000]]
        desgaste = [10, 22, 35, 48]
        modelo = LinearRegression().fit(horas, desgaste)
        pred = modelo.predict([[2500]])[0]
        
        res = "PREDICCIÓN DE MANTENIMIENTO\n" + "="*30 + "\n"
        res += f"Componente: Neumáticos LHD\nUso: 2500 horas\n"
        res += f"Desgaste Estimado: {pred:.2f}%\n"
        res += "\nEstatus: Programar en SAP rotación del neumático en 500h."
        self.lbl_info.config(text=res, fg="#2980b9")
#6. Carga de Imágenes y Entrenamiento (MNIST)
    def cargar_mnist(self):
        try:
            self.lbl_info.config(text="Descargando/Cargando MNIST... Espere.", fg="orange")
            self.root.update()
            transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
            self.trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
            self.lbl_info.config(text="✅ DATASET MNIST CARGADO\n\n- 60,000 imágenes disponibles.\n- Modelo CNN inicializado.\n- Listo para digitalizar formularios.", fg="#8e44ad")
        except Exception as e:
            messagebox.showerror("Error", "No se pudo cargar el dataset.")

    def ver_etiquetas(self):
        if hasattr(self, 'trainset'):
            res = "ETIQUETAS DEL DATASET (GROUND TRUTH)\n" + "="*35 + "\n"
            res += f"{'ID REGISTRO':<15} | {'VALOR REAL':<10}\n" + "-"*35 + "\n"
            for i in range(7):
                res += f"Imagen {i+1:02}        | Dígito: {self.trainset[i][1]}\n"
            self.lbl_info.config(text=res, fg="#d35400")
        else:
            messagebox.showwarning("Aviso", "Primero debe cargar el Dataset (Opción 3)")

# --- EJECUCIÓN DEL PROGRAMA ---
if __name__ == "__main__":
    root = tk.Tk()
    app = AppMantenimiento(root)
    root.mainloop()