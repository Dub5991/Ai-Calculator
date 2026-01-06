"""
GUI interface for AI Calculation Engine using Tkinter.
Modern, professional design with enhanced UX/UI for online deployment.
"""

import tkinter as tk
import tkinter.ttk as ttk
from tkinter import filedialog, messagebox
from typing import List, Optional, Callable

import numpy as np
from . import operations
from .io import load_matrix


class ModernButton(tk.Canvas):
    """Custom button with smooth hover effects and modern styling."""
    
    def __init__(self, parent, text, command, style="primary", width=130, height=40, **kwargs):
        super().__init__(parent, width=width, height=height, highlightthickness=0, **kwargs)
        
        # Color schemes following Material Design principles
        if style == "primary":
            self.bg_normal = "#22d3ee"
            self.bg_hover = "#06b6d4"
            self.bg_active = "#0891b2"
            self.fg_color = "#0b1220"
        elif style == "secondary":
            self.bg_normal = "#1e293b"
            self.bg_hover = "#334155"
            self.bg_active = "#475569"
            self.fg_color = "#e5e7eb"
        elif style == "success":
            self.bg_normal = "#10b981"
            self.bg_hover = "#059669"
            self.bg_active = "#047857"
            self.fg_color = "#ffffff"
        elif style == "danger":
            self.bg_normal = "#ef4444"
            self.bg_hover = "#dc2626"
            self.bg_active = "#b91c1c"
            self.fg_color = "#ffffff"
        
        self.text = text
        self.command = command
        self.width = width
        self.height = height
        
        self.config(bg=self.bg_normal)
        
        # Draw rounded button
        self.rect = self.create_rectangle(
            2, 2, width-2, height-2,
            fill=self.bg_normal, outline="", width=0
        )
        self.text_item = self.create_text(
            width//2, height//2,
            text=text, fill=self.fg_color,
            font=("Segoe UI Semibold", 10)
        )
        
        # Bind hover and click events
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)
        self.bind("<Button-1>", self.on_click)
        self.bind("<ButtonRelease-1>", self.on_release)
    
    def on_enter(self, event):
        self.itemconfig(self.rect, fill=self.bg_hover)
        self.config(cursor="hand2")
    
    def on_leave(self, event):
        self.itemconfig(self.rect, fill=self.bg_normal)
        self.config(cursor="")
    
    def on_click(self, event):
        self.itemconfig(self.rect, fill=self.bg_active)
    
    def on_release(self, event):
        self.itemconfig(self.rect, fill=self.bg_hover)
        if self.command:
            self.command()


class Tooltip:
    """Tooltip widget for enhanced user guidance."""
    
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip = None
        self.widget.bind("<Enter>", self.show)
        self.widget.bind("<Leave>", self.hide)
    
    def show(self, event=None):
        if self.tooltip or not self.text:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5
        
        self.tooltip = tk.Toplevel(self.widget)
        self.tooltip.wm_overrideredirect(True)
        self.tooltip.wm_geometry(f"+{x}+{y}")
        
        label = tk.Label(
            self.tooltip, text=self.text,
            background="#1e293b", foreground="#e5e7eb",
            relief="solid", borderwidth=1,
            font=("Segoe UI", 9), padx=10, pady=6
        )
        label.pack()
    
    def hide(self, event=None):
        if self.tooltip:
            self.tooltip.destroy()
            self.tooltip = None


def launch_gui() -> None:
    """Launch modern tensor editor with enhanced UX/UI for professional deployment."""

    # Modern color palette (Material Design / Tailwind inspired)
    colors = {
        'bg_primary': '#0f172a',      # Deep blue-gray base
        'bg_secondary': '#1e293b',    # Card backgrounds
        'bg_tertiary': '#0b1220',     # Input fields
        'accent': '#22d3ee',          # Cyan accent
        'accent_hover': '#06b6d4',    # Darker cyan
        'success': '#10b981',         # Green
        'danger': '#ef4444',          # Red
        'warning': '#f59e0b',         # Orange
        'text_primary': '#f1f5f9',    # Almost white
        'text_secondary': '#94a3b8',  # Muted gray
        'border': '#334155',          # Border color
    }
    
    # Initialize root window
    root = tk.Tk()
    root.title("AI Calculation Engine - Tensor Editor")
    root.configure(bg=colors['bg_primary'])
    root.geometry("1400x900")
    root.minsize(1200, 750)
    
    # Configure modern styling
    style = ttk.Style(root)
    style.theme_use("clam")
    
    style.configure("TFrame", background=colors['bg_primary'])
    style.configure("Card.TFrame", background=colors['bg_secondary'], relief=tk.FLAT)
    style.configure("TLabel", background=colors['bg_primary'], foreground=colors['text_primary'], font=("Segoe UI", 10))
    style.configure("Header.TLabel", background=colors['bg_primary'], foreground=colors['text_primary'], font=("Segoe UI", 24, "bold"))
    style.configure("SectionHeader.TLabel", background=colors['bg_secondary'], foreground=colors['accent'], font=("Segoe UI Semibold", 13))

    root.columnconfigure(0, weight=0)  # Sidebar
    root.columnconfigure(1, weight=1)  # Main content
    root.rowconfigure(0, weight=1)
    
    # ========== SIDEBAR ==========
    sidebar = tk.Frame(root, bg=colors['bg_secondary'], width=280)
    sidebar.grid(row=0, column=0, sticky="nsew")
    sidebar.grid_propagate(False)
    
    # Sidebar header with branding
    sidebar_header = tk.Frame(sidebar, bg=colors['bg_secondary'], height=80)
    sidebar_header.pack(fill="x", padx=20, pady=(20, 10))
    
    tk.Label(
        sidebar_header,
        text="⚡ AI Calculator",
        bg=colors['bg_secondary'],
        fg=colors['accent'],
        font=("Segoe UI", 18, "bold")
    ).pack(anchor="w")
    
    tk.Label(
        sidebar_header,
        text="Tensor Operations",
        bg=colors['bg_secondary'],
        fg=colors['text_secondary'],
        font=("Segoe UI", 10)
    ).pack(anchor="w")
    
    # Divider line
    tk.Frame(sidebar, bg=colors['border'], height=1).pack(fill="x", padx=20, pady=10)
    
    # Quick info panel
    info_frame = tk.Frame(sidebar, bg=colors['bg_secondary'])
    info_frame.pack(fill="x", padx=20, pady=10)
    
    tk.Label(
        info_frame,
        text="💡 QUICK GUIDE",
        bg=colors['bg_secondary'],
        fg=colors['text_secondary'],
        font=("Segoe UI", 9, "bold")
    ).pack(anchor="w", pady=(0, 10))
    
    guide_text = [
        "1. Configure matrix dimensions",
        "2. Enter values in the grids",
        "3. Select an operation",
        "4. View results below"
    ]
    
    for line in guide_text:
        tk.Label(
            info_frame,
            text=line,
            bg=colors['bg_secondary'],
            fg=colors['text_secondary'],
            font=("Segoe UI", 9),
            justify="left"
        ).pack(anchor="w", pady=2)
    
    # ========== MAIN CONTENT AREA ==========
    main_content = tk.Frame(root, bg=colors['bg_primary'])
    main_content.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
    main_content.columnconfigure(0, weight=1)
    main_content.rowconfigure(1, weight=1)
    
    # Page header
    header_frame = tk.Frame(main_content, bg=colors['bg_primary'])
    header_frame.grid(row=0, column=0, sticky="ew", pady=(0, 20))
    
    tk.Label(
        header_frame,
        text="Tensor Editor",
        bg=colors['bg_primary'],
        fg=colors['text_primary'],
        font=("Segoe UI", 24, "bold")
    ).pack(anchor="w")
    
    tk.Label(
        header_frame,
        text="Build and manipulate matrices with AI/ML operations",
        bg=colors['bg_primary'],
        fg=colors['text_secondary'],
        font=("Segoe UI", 11)
    ).pack(anchor="w", pady=(5, 0))
    
    # Scrollable canvas for content
    canvas_frame = tk.Frame(main_content, bg=colors['bg_primary'])
    canvas_frame.grid(row=1, column=0, sticky="nsew")
    canvas_frame.columnconfigure(0, weight=1)
    canvas_frame.rowconfigure(0, weight=1)

    canvas = tk.Canvas(canvas_frame, bg=colors['bg_primary'], highlightthickness=0)
    canvas.grid(row=0, column=0, sticky="nsew")

    scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
    scrollbar.grid(row=0, column=1, sticky="ns")
    canvas.config(yscrollcommand=scrollbar.set)

    scroll_frame = tk.Frame(canvas, bg=colors['bg_primary'])
    canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

    def on_frame_configure(event):
        canvas.configure(scrollregion=canvas.bbox("all"))

    scroll_frame.bind("<Configure>", on_frame_configure)

    def on_canvas_configure(event):
        canvas.itemconfig(canvas_window, width=event.width)

    canvas.bind("<Configure>", on_canvas_configure)

    def on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    canvas.bind_all("<MouseWheel>", on_mousewheel)

    scroll_frame.columnconfigure(0, weight=1)
    scroll_frame.columnconfigure(1, weight=1)
    
    # ========== MATRIX INPUT CARDS ==========
    matrices_frame = tk.Frame(scroll_frame, bg=colors['bg_primary'])
    matrices_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 20))
    matrices_frame.columnconfigure(0, weight=1)
    matrices_frame.columnconfigure(1, weight=1)
    
    # Helper function to create matrix cards
    def create_matrix_card(parent, title, column):
        """Create a modern matrix input card with enhanced styling."""
        card = tk.Frame(parent, bg=colors['bg_secondary'], relief=tk.FLAT)
        card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 10, 10 if column == 0 else 0))
        
        # Card header
        card_header = tk.Frame(card, bg=colors['bg_secondary'])
        card_header.pack(fill="x", padx=20, pady=(20, 10))
        
        tk.Label(
            card_header,
            text=title,
            bg=colors['bg_secondary'],
            fg=colors['text_primary'],
            font=("Segoe UI Semibold", 14)
        ).pack(side="left")
        
        # Import button placeholder
        import_btn_frame = tk.Frame(card_header, bg=colors['bg_secondary'])
        import_btn_frame.pack(side="right")
        
        # Dimension controls
        dim_frame = tk.Frame(card, bg=colors['bg_secondary'])
        dim_frame.pack(fill="x", padx=20, pady=(0, 15))
        
        # Rows control
        rows_frame = tk.Frame(dim_frame, bg=colors['bg_secondary'])
        rows_frame.pack(fill="x", pady=5)
        
        tk.Label(
            rows_frame,
            text="Rows",
            bg=colors['bg_secondary'],
            fg=colors['text_secondary'],
            font=("Segoe UI", 9)
        ).pack(side="left", padx=(0, 10))
        
        rows_var = tk.IntVar(value=3)
        rows_display = tk.Label(
            rows_frame,
            text="3",
            bg=colors['bg_tertiary'],
            fg=colors['accent'],
            font=("Segoe UI Semibold", 11),
            width=4,
            relief=tk.FLAT,
            padx=10, pady=5
        )
        rows_display.pack(side="right", padx=5)
        
        # Cols control
        cols_frame = tk.Frame(dim_frame, bg=colors['bg_secondary'])
        cols_frame.pack(fill="x", pady=5)
        
        tk.Label(
            cols_frame,
            text="Columns",
            bg=colors['bg_secondary'],
            fg=colors['text_secondary'],
            font=("Segoe UI", 9)
        ).pack(side="left", padx=(0, 10))
        
        cols_var = tk.IntVar(value=3)
        cols_display = tk.Label(
            cols_frame,
            text="3",
            bg=colors['bg_tertiary'],
            fg=colors['accent'],
            font=("Segoe UI Semibold", 11),
            width=4,
            relief=tk.FLAT,
            padx=10, pady=5
        )
        cols_display.pack(side="right", padx=5)
        
        # Grid container
        grid_container = tk.Frame(card, bg=colors['bg_secondary'])
        grid_container.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        
        grid_cells = []
        
        def rebuild_grid():
            """Rebuild the matrix grid with modern styling."""
            for widget in grid_container.winfo_children():
                widget.destroy()
            grid_cells.clear()
            
            rows = rows_var.get()
            cols = cols_var.get()
            
            for i in range(rows):
                row_cells = []
                for j in range(cols):
                    cell = tk.Entry(
                        grid_container,
                        width=8,
                        bg=colors['bg_tertiary'],
                        fg=colors['text_primary'],
                        font=("Cascadia Mono", 10),
                        justify="center",
                        relief=tk.FLAT,
                        highlightthickness=1,
                        highlightbackground=colors['border'],
                        highlightcolor=colors['accent']
                    )
                    cell.grid(row=i, column=j, padx=3, pady=3)
                    cell.insert(0, "0")
                    
                    # Add focus effects
                    def on_focus_in(e, c=cell):
                        c.config(highlightbackground=colors['accent'])
                    
                    def on_focus_out(e, c=cell):
                        c.config(highlightbackground=colors['border'])
                    
                    cell.bind("<FocusIn>", on_focus_in)
                    cell.bind("<FocusOut>", on_focus_out)
                    
                    row_cells.append(cell)
                grid_cells.append(row_cells)
        
        def update_rows(delta):
            new_val = max(1, min(10, rows_var.get() + delta))
            rows_var.set(new_val)
            rows_display.config(text=str(new_val))
            rebuild_grid()
        
        def update_cols(delta):
            new_val = max(1, min(10, cols_var.get() + delta))
            cols_var.set(new_val)
            cols_display.config(text=str(new_val))
            rebuild_grid()
        
        # Add +/- buttons using custom ModernButton
        btn_minus_rows = ModernButton(rows_frame, "−", lambda: update_rows(-1), "secondary", width=30, height=30)
        btn_minus_rows.pack(side="right", padx=2)
        
        btn_plus_rows = ModernButton(rows_frame, "+", lambda: update_rows(1), "primary", width=30, height=30)
        btn_plus_rows.pack(side="right", padx=2)
        
        btn_minus_cols = ModernButton(cols_frame, "−", lambda: update_cols(-1), "secondary", width=30, height=30)
        btn_minus_cols.pack(side="right", padx=2)
        
        btn_plus_cols = ModernButton(cols_frame, "+", lambda: update_cols(1), "primary", width=30, height=30)
        btn_plus_cols.pack(side="right", padx=2)
        
        rebuild_grid()
        
        return {
            'card': card,
            'grid_cells': grid_cells,
            'rows_var': rows_var,
            'cols_var': cols_var,
            'rebuild': rebuild_grid,
            'import_frame': import_btn_frame
        }
    
    matrix_a = create_matrix_card(matrices_frame, "📊 Matrix A", 0)
    matrix_b = create_matrix_card(matrices_frame, "📈 Matrix B", 1)
    
    # Add import functionality
    def import_matrix(matrix_data, matrix_name):
        """Import matrix from file with error handling."""
        file_path = filedialog.askopenfilename(
            title=f"Import Matrix {matrix_name}",
            filetypes=[
                ("CSV files", "*.csv"),
                ("JSON files", "*.json"),
                ("Text files", "*.txt"),
                ("All files", "*.*")
            ]
        )
        if not file_path:
            return
        
        try:
            matrix = load_matrix(file_path)
            matrix_data['rows_var'].set(matrix.shape[0])
            matrix_data['cols_var'].set(matrix.shape[1])
            matrix_data['rebuild']()
            
            # Populate grid cells
            for i in range(min(len(matrix_data['grid_cells']), matrix.shape[0])):
                for j in range(min(len(matrix_data['grid_cells'][i]), matrix.shape[1])):
                    matrix_data['grid_cells'][i][j].delete(0, tk.END)
                    matrix_data['grid_cells'][i][j].insert(0, str(matrix[i, j]))
            
            update_status(f"✓ Imported {matrix_name} ({matrix.shape[0]}×{matrix.shape[1]})", "success")
        except Exception as e:
            messagebox.showerror("Import Error", f"Failed to import matrix:\n{str(e)}")
            update_status(f"✗ Import failed", "error")
    
    # Add import buttons
    ModernButton(
        matrix_a['import_frame'], "📁 Import", lambda: import_matrix(matrix_a, "A"),
        "secondary", width=90, height=32
    ).pack()
    
    ModernButton(
        matrix_b['import_frame'], "📁 Import", lambda: import_matrix(matrix_b, "B"),
        "secondary", width=90, height=32
    ).pack()
    
    # ========== OPERATIONS PANEL ==========
    ops_section = tk.Frame(scroll_frame, bg=colors['bg_secondary'])
    ops_section.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 20))
    
    tk.Label(
        ops_section,
        text="🎯 Operations",
        bg=colors['bg_secondary'],
        fg=colors['text_primary'],
        font=("Segoe UI Semibold", 14)
    ).pack(anchor="w", padx=20, pady=(20, 15))
    
    ops_container = tk.Frame(ops_section, bg=colors['bg_secondary'])
    ops_container.pack(fill="both", padx=20, pady=(0, 20))
    
    # Helper functions to get matrix values
    def get_matrix_a_values():
        """Get Matrix A values as numpy array."""
        try:
            return np.array([[float(matrix_a['grid_cells'][i][j].get()) 
                            for j in range(len(matrix_a['grid_cells'][i]))] 
                           for i in range(len(matrix_a['grid_cells']))])
        except ValueError:
            raise ValueError("Invalid values in Matrix A")
    
    def get_matrix_b_values():
        """Get Matrix B values as numpy array."""
        try:
            return np.array([[float(matrix_b['grid_cells'][i][j].get()) 
                            for j in range(len(matrix_b['grid_cells'][i]))] 
                           for i in range(len(matrix_b['grid_cells']))])
        except ValueError:
            raise ValueError("Invalid values in Matrix B")
    
    # Result display (defined here for use in execute_operation)
    result_display = None
    status_label = None
    
    def update_status(message, status_type="info"):
        """Update status bar with colored message."""
        color_map = {
            "success": colors['success'],
            "error": colors['danger'],
            "warning": colors['warning'],
            "info": colors['accent']
        }
        if status_label:
            status_label.config(
                text=f"● {message}",
                fg=color_map.get(status_type, colors['text_secondary'])
            )
    
    def execute_operation(op_func, op_name, requires_b=False):
        """Execute an operation and display results with feedback."""
        try:
            a = get_matrix_a_values()
            
            if requires_b:
                b = get_matrix_b_values()
                result = op_func(a, b)
            else:
                result = op_func(a)
            
            # Display result
            result_display.config(state="normal")
            result_display.delete("1.0", tk.END)
            
            if isinstance(result, (int, float, np.number)):
                result_display.insert(tk.END, f"{op_name}\n\n")
                result_display.insert(tk.END, f"Result: {result:.6f}")
            else:
                result_display.insert(tk.END, f"{op_name}\n")
                result_display.insert(tk.END, f"Shape: {result.shape}\n\n")
                result_display.insert(tk.END, str(result))
            
            result_display.config(state="disabled")
            update_status(f"✓ {op_name} computed successfully", "success")
            
        except Exception as e:
            result_display.config(state="normal")
            result_display.delete("1.0", tk.END)
            result_display.insert(tk.END, f"❌ Error: {str(e)}")
            result_display.config(state="disabled")
            update_status(f"✗ Error: {str(e)}", "error")
    
    # Operation categories with tooltips
    categories = [
        {
            "name": "🔢 Linear Algebra",
            "ops": [
                ("A + B", lambda: execute_operation(operations.add_matrices, "Addition (A + B)", True)),
                ("A − B", lambda: execute_operation(operations.subtract_matrices, "Subtraction (A − B)", True)),
                ("A × B", lambda: execute_operation(operations.multiply_matrices, "Multiplication (A × B)", True)),
                ("A ÷ B", lambda: execute_operation(operations.divide_matrices, "Division (A ÷ B)", True)),
                ("Transpose A", lambda: execute_operation(operations.transpose, "Transpose(A)", False)),
                ("Transpose B", lambda: execute_operation(lambda x: operations.transpose(get_matrix_b_values()), "Transpose(B)", False)),
            ]
        },
        {
            "name": "⚡ Activation Functions",
            "ops": [
                ("ReLU", lambda: execute_operation(operations.relu, "ReLU(A)", False)),
                ("Sigmoid", lambda: execute_operation(operations.sigmoid, "Sigmoid(A)", False)),
                ("Tanh", lambda: execute_operation(operations.tanh_activation, "Tanh(A)", False)),
                ("Leaky ReLU", lambda: execute_operation(operations.leaky_relu, "Leaky ReLU(A)", False)),
                ("Softmax", lambda: execute_operation(operations.softmax, "Softmax(A)", False)),
            ]
        },
        {
            "name": "📊 Loss Functions",
            "ops": [
                ("MSE", lambda: execute_operation(operations.mse_loss, "MSE Loss(A, B)", True)),
                ("MAE", lambda: execute_operation(operations.mae_loss, "MAE Loss(A, B)", True)),
                ("Cross-Entropy", lambda: execute_operation(operations.cross_entropy_loss, "Cross-Entropy(A, B)", True)),
            ]
        },
        {
            "name": "🎯 Utilities",
            "ops": [
                ("Normalize", lambda: execute_operation(operations.normalize, "Normalize(A)", False)),
                ("Standardize", lambda: execute_operation(operations.standardize, "Standardize(A)", False)),
            ]
        },
    ]
    
    # Create operation buttons by category
    for idx, category in enumerate(categories):
        cat_frame = tk.Frame(ops_container, bg=colors['bg_secondary'])
        cat_frame.pack(fill="x", pady=10)
        
        tk.Label(
            cat_frame,
            text=category["name"],
            bg=colors['bg_secondary'],
            fg=colors['text_secondary'],
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(0, 8))
        
        btn_container = tk.Frame(cat_frame, bg=colors['bg_secondary'])
        btn_container.pack(fill="x")
        
        for i, (label, cmd) in enumerate(category["ops"]):
            btn_style = "primary" if "Linear" in category["name"] or "Loss" in category["name"] else "secondary"
            btn = ModernButton(btn_container, label, cmd, btn_style, width=140, height=38)
            btn.pack(side="left", padx=5, pady=2)
    
    # ========== RESULT DISPLAY ==========
    result_section = tk.Frame(scroll_frame, bg=colors['bg_secondary'])
    result_section.grid(row=2, column=0, columnspan=2, sticky="nsew")
    result_section.columnconfigure(0, weight=1)
    result_section.rowconfigure(1, weight=1)
    
    tk.Label(
        result_section,
        text="📋 Results",
        bg=colors['bg_secondary'],
        fg=colors['text_primary'],
        font=("Segoe UI Semibold", 14)
    ).grid(row=0, column=0, sticky="w", padx=20, pady=(20, 15))
    
    # Result text display
    result_display = tk.Text(
        result_section,
        height=12,
        bg=colors['bg_tertiary'],
        fg=colors['text_primary'],
        font=("Cascadia Mono", 10),
        relief=tk.FLAT,
        padx=15,
        pady=15,
        wrap=tk.WORD
    )
    result_display.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
    result_display.insert("1.0", "Ready to perform calculations.\n\nConfigure your matrices and select an operation to begin.")
    result_display.config(state="disabled")
    
    # Status bar
    status_frame = tk.Frame(result_section, bg=colors['bg_tertiary'], height=40)
    status_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 20))
    status_frame.grid_propagate(False)
    
    status_label = tk.Label(
        status_frame,
        text="● Ready",
        bg=colors['bg_tertiary'],
        fg=colors['success'],
        font=("Segoe UI", 10),
        anchor="w"
    )
    status_label.pack(side="left", padx=15, fill="both", expand=True)
    
    # Initial status
    update_status("Ready - Configure matrices and select an operation", "info")
    
    root.mainloop()

