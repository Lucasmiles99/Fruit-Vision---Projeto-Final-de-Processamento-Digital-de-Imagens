import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import subprocess
import sys
import threading
import queue
import os

from PIL import Image, ImageTk

RAIZ = Path(__file__).resolve().parent
RESULTADOS = RAIZ / "resultados"

class FruitVisionApp:

    def __init__(self, root):

        self.root = root

        root.title(
            "Fruit Vision | Processamento Digital de Imagens"
        )

        root.geometry("1100x780")
        root.minsize(850, 650)

        self.a = tk.StringVar()
        self.b = tk.StringVar()

        self.filtro = tk.StringVar(value="gaussiano")
        self.brilho = tk.IntVar(value=0)

        self.status = tk.StringVar(
            value="Selecione uma imagem para começar."
        )

        self.fila = queue.Queue()
        self.fotos = []
        self.botoes = []

        painel = ttk.Frame(root, padding=16)
        painel.pack(fill="both", expand=True)

        ttk.Label(
            painel,
            text="FRUIT VISION",
            font=("Segoe UI", 24, "bold")
        ).pack(anchor="w")

        ttk.Label(
            painel,
            text="Reconhecimento e comparação visual de frutas cítricas"
        ).pack(anchor="w", pady=(0, 12))

        for titulo, variavel in [
            ("Fruta A", self.a),
            ("Fruta B", self.b)
        ]:

            linha = ttk.Frame(painel)
            linha.pack(fill="x", pady=3)

            ttk.Label(
                linha,
                text=titulo,
                width=10
            ).pack(side="left")

            ttk.Entry(
                linha,
                textvariable=variavel
            ).pack(
                side="left",
                fill="x",
                expand=True,
                padx=6
            )

            ttk.Button(
                linha,
                text="Selecionar",
                command=lambda v=variavel: self.selecionar(v)
            ).pack(side="left")

        linha = ttk.Frame(painel)
        linha.pack(fill="x", pady=10)

        for texto, acao in [
            ("Reconhecer fruta(s)", self.reconhecer),
            ("Comparar A e B", self.comparar),
            ("Pré-processar A", self.pre_processar)
        ]:

            botao = ttk.Button(
                linha,
                text=texto,
                command=acao
            )

            botao.pack(side="left", padx=4)

            self.botoes.append(botao)

        ttk.Button(
            linha,
            text="Abrir resultados",
            command=self.abrir_resultados
        ).pack(side="left", padx=4)

        opcoes = ttk.Frame(painel)
        opcoes.pack(fill="x")

        ttk.Label(
            opcoes,
            text="Filtro:"
        ).pack(side="left")

        ttk.Combobox(
            opcoes,
            textvariable=self.filtro,
            values=[
                "gaussiano",
                "mediana",
                "bilateral",
                "nenhum"
            ],
            state="readonly",
            width=15
        ).pack(side="left", padx=6)

        ttk.Label(
            opcoes,
            text="Brilho:"
        ).pack(side="left", padx=6)

        ttk.Spinbox(
            opcoes,
            from_=-255,
            to=255,
            textvariable=self.brilho,
            width=7
        ).pack(side="left")

        self.abas = ttk.Notebook(painel)

        self.abas.pack(
            fill="both",
            expand=True,
            pady=12
        )

        self.visual = ttk.Frame(self.abas)

        self.abas.add(
            self.visual,
            text="Visualização"
        )

        self.log = tk.Text(
            self.abas,
            wrap="word",
            font=("Consolas", 10),
            state="disabled"
        )

        self.abas.add(
            self.log,
            text="Relatório de execução"
        )

        ttk.Label(
            painel,
            textvariable=self.status,
            wraplength=950
        ).pack(anchor="w")

        ttk.Label(
            painel,
            text=(
                "Análise visual experimental: "
                "não determina segurança para consumo."
            )
        ).pack(anchor="w")

        root.after(100, self.verificar_fila)

    def selecionar(self, variavel):

        caminho = filedialog.askopenfilename(
            filetypes=[
                (
                    "Imagens",
                    "*.jpg *.jpeg *.png *.bmp *.webp"
                ),
                ("Todos os arquivos", "*.*")
            ]
        )

        if caminho:

            variavel.set(caminho)

            self.mostrar([
                ("Fruta A", self.a.get()),
                ("Fruta B", self.b.get())
            ])

    def mostrar(self, imagens):

        for widget in self.visual.winfo_children():
            widget.destroy()

        self.fotos.clear()

        for i, (titulo, caminho) in enumerate(imagens):

            quadro = ttk.Frame(
                self.visual,
                padding=6
            )

            quadro.grid(
                row=i // 3,
                column=i % 3,
                sticky="nsew"
            )

            self.visual.columnconfigure(
                i % 3,
                weight=1
            )

            ttk.Label(
                quadro,
                text=titulo
            ).pack()

            try:

                with Image.open(caminho) as original:

                    imagem = original.convert("RGB")

                    imagem.thumbnail(
                        (
                            300,
                            220 if len(imagens) > 3 else 320
                        )
                    )

                foto = ImageTk.PhotoImage(imagem)

                self.fotos.append(foto)

                ttk.Label(
                    quadro,
                    image=foto
                ).pack()

            except (OSError, ValueError):

                ttk.Label(
                    quadro,
                    text="Imagem indisponível"
                ).pack()

        self.abas.select(self.visual)

    def caminho(self, variavel):

        p = Path(variavel.get())

        if not variavel.get() or not p.is_file():

            raise ValueError(
                "Selecione uma imagem válida."
            )

        return p.resolve()

    def reconhecer(self):

        try:

            a = self.caminho(self.a)

            self.executar(
                [
                    "main.py",
                    str(a)
                ],
                [
                    ("Original", a),
                    (
                        "Reconhecimento",
                        RESULTADOS /
                        f"{a.stem}_reconhecimento.png"
                    ),
                    (
                        "Máscara",
                        RESULTADOS /
                        f"{a.stem}_mascara.png"
                    )
                ]
            )

        except ValueError as e:

            messagebox.showerror(
                "Fruit Vision",
                str(e)
            )

    def comparar(self):

        try:

            a = self.caminho(self.a)
            b = self.caminho(self.b)

            pasta = (
                RESULTADOS /
                "comparacoes" /
                f"{a.stem}_vs_{b.stem}"
            )

            self.executar(
                [
                    "main.py",
                    "--comparar",
                    str(a),
                    str(b)
                ],
                [
                    ("Fruta A", a),
                    ("Fruta B", b),
                    (
                        "Gráfico comparativo",
                        pasta / "grafico_comparativo.png"
                    ),
                    (
                        "Máscara A",
                        pasta / "fruta_a_mascara.png"
                    ),
                    (
                        "Máscara B",
                        pasta / "fruta_b_mascara.png"
                    )
                ]
            )

        except ValueError as e:

            messagebox.showerror(
                "Fruit Vision",
                str(e)
            )

    def pre_processar(self):

        try:

            a = self.caminho(self.a)

            brilho = self.brilho.get()

            if not -255 <= brilho <= 255:

                raise ValueError(
                    "Brilho deve estar entre -255 e 255."
                )

            pasta = (
                RESULTADOS /
                "pre_processamento" /
                a.stem
            )

            self.executar(
                [
                    "pre_processamento.py",
                    str(a),
                    "--brilho",
                    str(brilho),
                    "--filtro",
                    self.filtro.get()
                ],
                [
                    (
                        "Original",
                        pasta / "original.png"
                    ),
                    (
                        "Processada",
                        pasta / "processada.png"
                    ),
                    (
                        "Escala de cinza",
                        pasta / "cinza.png"
                    ),
                    (
                        "Histograma original",
                        pasta / "histograma_original.png"
                    ),
                    (
                        "Histograma processado",
                        pasta / "histograma_processado.png"
                    )
                ]
            )

        except (ValueError, tk.TclError) as e:

            messagebox.showerror(
                "Fruit Vision",
                str(e)
            )

    def executar(self, args, imagens):

        for botao in self.botoes:

            botao.configure(state="disabled")

        self.status.set("Processando...")

        def tarefa():

            try:

                resultado = subprocess.run(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        *args
                    ],
                    cwd=RAIZ,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace"
                )

                self.fila.put(
                    (
                        resultado.returncode,
                        resultado.stdout +
                        "\n" +
                        resultado.stderr,
                        imagens
                    )
                )

            except Exception as e:

                self.fila.put(
                    (1, str(e), [])
                )

        threading.Thread(
            target=tarefa,
            daemon=True
        ).start()

    def verificar_fila(self):

        try:

            codigo, texto, imagens = (
                self.fila.get_nowait()
            )

        except queue.Empty:

            pass

        else:

            self.log.configure(state="normal")

            self.log.delete("1.0", "end")
            self.log.insert("end", texto)

            self.log.configure(state="disabled")

            for botao in self.botoes:

                botao.configure(state="normal")

            if codigo == 0:

                self.status.set(
                    "Processamento concluído. "
                    "Consulte o relatório de execução."
                )

                self.mostrar(imagens)

            else:

                self.status.set(
                    "Falha no processamento. "
                    "Consulte o relatório."
                )

                self.abas.select(self.log)

                messagebox.showerror(
                    "Fruit Vision",
                    "Não foi possível concluir a operação. "
                    "Consulte o relatório."
                )

        self.root.after(
            100,
            self.verificar_fila
        )

    def abrir_resultados(self):

        RESULTADOS.mkdir(exist_ok=True)

        try:

            os.startfile(str(RESULTADOS))

        except (OSError, AttributeError) as e:

            messagebox.showerror(
                "Fruit Vision",
                str(e)
            )

if __name__ == "__main__":

    root = tk.Tk()

    FruitVisionApp(root)

    root.mainloop()