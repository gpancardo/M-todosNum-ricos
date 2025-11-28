import streamlit as st
import numpy as np
import ast
import pandas as pd
import matplotlib.pyplot as plt

# Configuración de la página
st.set_page_config(
    page_title="Calculadora de Métodos Numéricos",
    page_icon="🧮",
    layout="wide"
)

# Aplicar estilo Bauhaus con colores suaves
st.markdown("""
<style>
    .main {
        background-color: #FFF8E1;
    }
    .stApp {
        background: #FFF8E1;
    }
    .stButton>button {
        background-color: #FFB74D;
        color: #5D4037;
        border-radius: 0px;
        border: 2px solid #4FC3F7;
        font-weight: 700;
        font-size: 14px;
        padding: 10px 24px;
    }
    .stButton>button:hover {
        background-color: #4FC3F7;
        border: 2px solid #FFB74D;
        color: #FFFFFF;
    }
    .stSelectbox>div>div>select {
        background-color: #E3F2FD;
        color: #1565C0;
        border: 2px solid #FFB74D;
        border-radius: 0px;
        font-weight: bold;
    }
    .stNumberInput>div>div>input {
        background-color: #E3F2FD;
        color: #1565C0;
        border: 1px solid #FFB74D;
        border-radius: 0px;
    }
    .stTextInput>div>div>input {
        background-color: #E3F2FD;
        color: #1565C0;
        border: 1px solid #4FC3F7;
        border-radius: 0px;
    }
    .stTextArea>div>div>textarea {
        background-color: #E3F2FD;
        color: #1565C0;
        border: 1px solid #FFB74D;
        border-radius: 0px;
    }
    .stRadio>div {
        background-color: #E3F2FD;
        border: 1px solid #4FC3F7;
        padding: 10px;
        border-radius: 0px;
    }
    .stRadio>div>label>div:first-child {
        background-color: #FFB74D !important;
    }
    .stRadio>div>label>div:last-child {
        color: #1565C0 !important;
        font-weight: bold;
    }
    h1, h2, h3 {
        color: #D84315 !important;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .stAlert {
        border-radius: 0px;
        border: 2px solid #FFB74D;
    }
    .stDataFrame {
        border: 1px solid #4FC3F7;
    }
    .sidebar .sidebar-content {
        background-color: #E3F2FD;
        border-right: 3px solid #FFB74D;
    }
    .css-1d391kg {
        background-color: #E3F2FD;
    }
</style>
""", unsafe_allow_html=True)

class CalculadoraNumerica:
    def __init__(self):
        self.metodos = ["Jacobi", "Gauss-Seidel", "Gauss-Jordan"]
    
    def verificar_diagonal_dominante(self, A):
        """Verifica si la matriz es diagonalmente dominante"""
        A = np.array(A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return False
        n = A.shape[0]
        for i in range(n):
            suma_fila = sum(abs(A[i, j]) for j in range(n) if j != i)
            if abs(A[i, i]) <= suma_fila:
                return False
        return True
    
    def jacobi(self, A, b, x0, tol=1e-6, max_iter=100):
        """
        Método de Jacobi corregido
        x_i^(k+1) = (b_i - Σ(j≠i) a_ij * x_j^k) / a_ii

        Returns:
            x: solución aproximada
            historial: lista de aproximaciones por iteración (incluye x0)
            residuos: lista de ||Ax - b|| por iteración (incluye residuo inicial)
            convergencias: lista booleana si residuo < tol
            iter_count: número de iteraciones realizadas
        """
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)
        x0 = np.array(x0, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A debe ser una matriz cuadrada")
        n = len(b)
        if A.shape[0] != n:
            raise ValueError("Dimensiones de A y b no coinciden")
        if len(x0) != n:
            raise ValueError("Dimensión de x0 no coincide con el sistema")
        x = x0.copy()
        historial = [x0.copy()]
        residuos = [np.linalg.norm(np.dot(A, x0) - b)]
        convergencias = [residuos[0] < tol]
        
        for k in range(max_iter):
            x_new = np.zeros_like(x)
            for i in range(n):
                suma = 0
                for j in range(n):
                    if j != i:
                        suma += A[i, j] * x[j]
                if abs(A[i, i]) < 1e-12:
                    raise ValueError(f"Elemento diagonal nulo o casi nulo en fila {i+1} (necesario pivoteo).")
                x_new[i] = (b[i] - suma) / A[i, i]
            
            # Calcular error antes de actualizar
            error = np.linalg.norm(x_new - x, ord=np.inf)
            # Calcular residuo y estado de convergencia
            residuo = np.linalg.norm(np.dot(A, x_new) - b)
            residuos.append(residuo)
            convergencias.append(residuo < tol)
            historial.append(x_new.copy())
            
            if error < tol:
                break

            x = x_new.copy()

        # Retornar la última aproximación
        return x, historial, residuos, convergencias, len(historial)-1
    
    def gauss_seidel(self, A, b, x0, tol=1e-6, max_iter=100):
        """
        Método de Gauss-Seidel corregido
        x_i^(k+1) = (b_i - Σ(j<i) a_ij * x_j^(k+1) - Σ(j>i) a_ij * x_j^k) / a_ii

        Returns:
            x: solución aproximada
            historial: lista de aproximaciones por iteración (incluye x0)
            residuos: lista de ||Ax - b|| por iteración (incluye residuo inicial)
            convergencias: lista booleana si residuo < tol
            iter_count: número de iteraciones realizadas
        """
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)
        x0 = np.array(x0, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A debe ser una matriz cuadrada")
        n = len(b)
        if A.shape[0] != n:
            raise ValueError("Dimensiones de A y b no coinciden")
        if len(x0) != n:
            raise ValueError("Dimensión de x0 no coincide con el sistema")
        x = x0.copy()
        historial = [x0.copy()]
        residuos = [np.linalg.norm(np.dot(A, x0) - b)]
        convergencias = [residuos[0] < tol]
        
        for k in range(max_iter):
            x_old = x.copy()
            for i in range(n):
                suma = 0
                # Suma con valores ya actualizados (j < i)
                for j in range(i):
                    suma += A[i, j] * x[j]
                # Suma con valores no actualizados (j > i)
                for j in range(i+1, n):
                    suma += A[i, j] * x_old[j]
                
                if abs(A[i, i]) < 1e-12:
                    raise ValueError(f"Elemento diagonal nulo o casi nulo en fila {i+1} (necesario pivoteo).")
                x[i] = (b[i] - suma) / A[i, i]
            
            historial.append(x.copy())
            # Residuo y convergencia
            residuo = np.linalg.norm(np.dot(A, x) - b)
            residuos.append(residuo)
            convergencias.append(residuo < tol)
            
            # Calcular error entre iteraciones
            error = np.linalg.norm(x - x_old, ord=np.inf)
            if error < tol:
                break
                
        return x, historial, residuos, convergencias, len(historial)-1
    
    def gauss_jordan(self, A, b):
        """
        Método de Gauss-Jordan corregido
        Transforma la matriz aumentada [A|b] en [I|solucion]
        """
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A debe ser una matriz cuadrada")
        n = len(b)
        if A.shape[0] != n:
            raise ValueError("Dimensiones de A y b no coinciden")
        # Crear matriz aumentada
        Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
        historial = [Ab.copy()]
        
        for i in range(n):
            # Pivoteo parcial
            max_row = np.argmax(np.abs(Ab[i:, i])) + i
            if max_row != i:
                Ab[[i, max_row]] = Ab[[max_row, i]]
                historial.append(Ab.copy())
            
            # Hacer 1 el elemento diagonal
            pivot = Ab[i, i]
            if abs(pivot) < 1e-10:
                raise ValueError("Matriz singular o casi singular")
            
            Ab[i] = Ab[i] / pivot
            historial.append(Ab.copy())
            
            # Eliminación en todas las otras filas
            for j in range(n):
                if j != i:
                    factor = Ab[j, i]
                    Ab[j] = Ab[j] - factor * Ab[i]
                    historial.append(Ab.copy())
        
        solucion = Ab[:, -1]
        residuo_final = np.linalg.norm(np.dot(A, solucion) - b)
        return solucion, historial, residuo_final

def funcion_sistema(x, A, b):
    """Calcula el valor de la función F(x) = Ax - b"""
    return np.dot(A, x) - b

def main():
    st.markdown("<h1 style='text-align: center;'>CALCULADORA DE MÉTODOS NUMÉRICOS</h1>", 
                unsafe_allow_html=True)
    
    calc = CalculadoraNumerica()
    
    with st.sidebar:
        st.markdown("### CONFIGURACIÓN")
        metodo = st.selectbox("**MÉTODO:**", calc.metodos)
        
        st.markdown("### ENTRADA DE DATOS")
        opcion_entrada = st.radio("**FORMA DE ENTRADA:**", 
                                ["Matriz manual", "Ingresar valores"])
        
        # Inicializar parámetros
        tol = 1e-6
        max_iter = 100
        
        if opcion_entrada == "Matriz manual":
            st.markdown("**FORMATO:** `[[a11, a12, ...], [a21, a22, ...], ...]`")
            matriz_input = st.text_area("MATRIZ A:", "[[4, 1, 1], [1, 4, 1], [1, 1, 4]]")
            vector_input = st.text_area("VECTOR b:", "[6, 6, 6]")
            if metodo in ["Jacobi", "Gauss-Seidel"]:
                x0_input = st.text_area("VECTOR INICIAL x₀:", "[0, 0, 0]")
            # Guardar en session_state para su uso posterior
            if 'matriz_input' not in st.session_state:
                st.session_state['matriz_input'] = matriz_input
            if 'vector_input' not in st.session_state:
                st.session_state['vector_input'] = vector_input
        else:
            n = st.number_input("TAMAÑO DEL SISTEMA:", min_value=2, max_value=10, value=3)
            
            st.markdown("**MATRIZ A:**")
            A_manual = []
            cols = st.columns(n)
            for i in range(n):
                fila = []
                for j in range(n):
                    with cols[j]:
                        valor = st.number_input(f"A[{i+1},{j+1}]", 
                                              value=4.0 if i==j else 1.0,
                                              key=f"A_{i}_{j}")
                        fila.append(valor)
                A_manual.append(fila)
            
            st.markdown("**VECTOR b:**")
            b_manual = []
            cols_b = st.columns(n)
            for i in range(n):
                with cols_b[i]:
                    valor = st.number_input(f"b[{i+1}]", value=6.0, key=f"b_{i}")
                    b_manual.append(valor)
            
            if metodo in ["Jacobi", "Gauss-Seidel"]:
                st.markdown("**VECTOR INICIAL x₀:**")
                x0_manual = []
                cols_x0 = st.columns(n)
                for i in range(n):
                    with cols_x0[i]:
                        valor = st.number_input(f"x₀[{i+1}]", value=0.0, key=f"x0_{i}")
                        x0_manual.append(valor)
        
        if metodo in ["Jacobi", "Gauss-Seidel"]:
            st.markdown("### PARÁMETROS ITERATIVOS")
            tol = st.number_input("TOLERANCIA:", value=1e-6, format="%.0e")
            max_iter = st.number_input("MÁXIMO ITERACIONES:", value=100)

    # Procesar entrada
    try:
        if opcion_entrada == "Matriz manual":
            # Use ast.literal_eval for safe parsing
            A = np.array(ast.literal_eval(matriz_input))
            b = np.array(ast.literal_eval(vector_input))
            if metodo in ["Jacobi", "Gauss-Seidel"]:
                # Guardar x0 en session state para ser reutilizado si es necesario
                if 'x0_input' not in st.session_state:
                    st.session_state['x0_input'] = x0_input
                x0 = np.array(ast.literal_eval(st.session_state.get('x0_input', x0_input)))
        else:
            A = np.array(A_manual)
            b = np.array(b_manual)
            if metodo in ["Jacobi", "Gauss-Seidel"]:
                x0 = np.array(x0_manual)
        
        # Validación de dimensiones
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("La matriz A debe ser cuadrada")
        n = len(b)
        if A.shape[0] != n:
            raise ValueError("La dimensión de b no coincide con A")
        # Validar parámetros iterativos
        if max_iter is not None and max_iter <= 0:
            raise ValueError("El número máximo de iteraciones debe ser mayor que 0")
        if tol is not None and tol <= 0:
            raise ValueError("La tolerancia debe ser mayor que 0")
        
    except Exception as e:
        st.error(f"ERROR EN FORMATO: {str(e)}")
        return
    
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        if st.button("EJECUTAR CÁLCULO", width='stretch'):
            if metodo in ["Jacobi", "Gauss-Seidel"]:
                ejecutar_calculo(calc, metodo, A, b, n, opcion_entrada, tol, max_iter, x0)
            else:
                ejecutar_calculo(calc, metodo, A, b, n, opcion_entrada)

def ejecutar_calculo(calc, metodo, A, b, n, opcion_entrada, tol=None, max_iter=None, x0=None):
    st.markdown("---")
    st.markdown("### INFORMACIÓN DEL SISTEMA")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**MATRIZ A:**")
        st.dataframe(pd.DataFrame(A), width='stretch')
    with col2:
        st.markdown("**VECTOR b:**")
        st.dataframe(pd.DataFrame(b.reshape(-1,1), columns=['b']), width='stretch')
    
    try:
        # Verificar condiciones para métodos iterativos
        if metodo in ["Jacobi", "Gauss-Seidel"]:
            if x0 is None:
                if opcion_entrada == "Matriz manual":
                    x0 = np.array(ast.literal_eval(st.session_state.get('x0_input', '[0, 0, 0]')))
                else:
                    x0 = np.array([st.session_state.get(f'x0_{i}', 0.0) for i in range(n)])

            st.markdown("**VECTOR INICIAL x₀:**")
            st.write(x0)
            
            # Verificar diagonal dominante
            if calc.verificar_diagonal_dominante(A):
                st.success("✅ La matriz es diagonalmente dominante - convergencia garantizada")
            else:
                st.warning("⚠️ La matriz NO es diagonalmente dominante - la convergencia no está garantizada")
        
        # Ejecutar método seleccionado
        if metodo == "Jacobi":
            solucion, historial, residuos, convergencias, iteraciones = calc.jacobi(A, b, x0, tol, max_iter)
            
        elif metodo == "Gauss-Seidel":
            solucion, historial, residuos, convergencias, iteraciones = calc.gauss_seidel(A, b, x0, tol, max_iter)
            
        elif metodo == "Gauss-Jordan":
            solucion, historial, residuo_final = calc.gauss_jordan(A, b)
            iteraciones = len(historial)
        
        st.markdown("### SOLUCIÓN")
        sol_df = pd.DataFrame(solucion.reshape(-1,1), columns=['x'], 
                             index=[f'x{i+1}' for i in range(len(solucion))])
        st.dataframe(sol_df.style.format("{:.8f}"), width='stretch')
        
        # Verificar solución
        residuo = np.linalg.norm(np.dot(A, solucion) - b)
        st.markdown(f"**ERROR RESIDUAL:** `{residuo:.2e}`")
        # Mostrar si convergió en iterativos según el criterio de residuo
        if metodo in ["Jacobi", "Gauss-Seidel"]:
            try:
                if convergencias[-1] or (len(residuos) > 0 and residuos[-1] < tol):
                    st.success("✅ El método convergió según la tolerancia indicada")
                else:
                    st.warning("⚠️ El método NO convergió según la tolerancia indicada")
            except Exception:
                pass
        
        st.markdown("---")
        st.markdown("### PROCESO ITERATIVO")
        
        if metodo in ["Jacobi", "Gauss-Seidel"]:
            # Crear tabla de iteraciones
            iter_data = []
            for k, xk in enumerate(historial):
                # Usar residuos y convergencia calculadas en el método
                resid_k = residuos[k] if k < len(residuos) else np.linalg.norm(funcion_sistema(xk, A, b))
                conv_k = convergencias[k] if k < len(convergencias) else False
                iter_data.append([k] + [f"{val:.6f}" for val in xk] + [f"{resid_k:.2e}", 'Sí' if conv_k else 'No'])

            columnas = ['Iter'] + [f'x{i+1}' for i in range(n)] + ['Residuo', 'Convergió']
            iter_df = pd.DataFrame(iter_data, columns=columnas)
            st.dataframe(iter_df, width='stretch')
            
            # GRÁFICA DE LA FUNCIÓN F(x) = Ax - b
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Gráfica 1: Convergencia de las variables
            iteraciones_lista = list(range(len(historial)))
            for i in range(n):
                valores = [historial[k][i] for k in range(len(historial))]
                ax1.plot(iteraciones_lista, valores, marker='o', linewidth=2, 
                       markersize=4, label=f'x{i+1}')
            
            ax1.set_xlabel('Iteración', fontsize=12, color='#D84315', fontweight='bold')
            ax1.set_ylabel('Valor de la Variable', fontsize=12, color='#D84315', fontweight='bold')
            ax1.set_title('CONVERGENCIA DE VARIABLES', color='#1565C0', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3, color='#FFB74D')
            ax1.legend(facecolor='#E3F2FD', edgecolor='#1565C0')
            ax1.set_facecolor('#FAFAFA')
            
            # Gráfica 2: COMPONENTES DE LA FUNCIÓN F(x) = Ax - b
            F_historial = []
            for xk in historial:
                F_x = funcion_sistema(xk, A, b)
                F_historial.append(F_x)
            
            # Graficar cada componente de F(x)
            for i in range(n):
                valores_F = [F_historial[k][i] for k in range(len(F_historial))]
                ax2.plot(iteraciones_lista, valores_F, marker='s', linewidth=2, 
                        markersize=4, label=f'F(x){i+1}')
            
            # Línea en y=0 para referencia
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
            
            ax2.set_xlabel('Iteración', fontsize=12, color='#D84315', fontweight='bold')
            ax2.set_ylabel('Valor de F(x) = Ax - b', fontsize=12, color='#D84315', fontweight='bold')
            ax2.set_title('COMPORTAMIENTO DE LA FUNCIÓN F(x)', color='#1565C0', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3, color='#FFB74D')
            ax2.legend(facecolor='#E3F2FD', edgecolor='#1565C0')
            ax2.set_facecolor('#FAFAFA')
            
            # Graficar residuo por iteración (si está disponible)
            try:
                resid_vals = residuos if 'residuos' in locals() else [np.linalg.norm(f) for f in F_historial]
                ax2.plot(iteraciones_lista, resid_vals, linestyle='--', color='black', linewidth=2, label='||F(x)||')
            except Exception:
                pass
            # Estilizar ejes
            for ax in [ax1, ax2]:
                for spine in ax.spines.values():
                    spine.set_color('#D84315')
                    spine.set_linewidth(2)
                ax.tick_params(colors='#5D4037')
            
            fig.patch.set_facecolor('#FFF8E1')
            plt.tight_layout()
            st.pyplot(fig)
            
            st.markdown(f"**ITERACIONES REALIZADAS:** `{iteraciones}`")
            
        else:  # Gauss-Jordan
            st.markdown("### PROCESO DE ELIMINACIÓN")
            # Mostrar solo pasos clave
            pasos_clave = [0, 2, 5, 8]  # Ajustar según necesidad
            for i, paso_idx in enumerate(pasos_clave):
                if paso_idx < len(historial):
                    st.markdown(f"**PASO {i+1}:**")
                    paso_df = pd.DataFrame(historial[paso_idx][:, :-1], 
                                         columns=[f'a{j+1}' for j in range(n)])
                    paso_df['b'] = historial[paso_idx][:, -1]
                    st.dataframe(paso_df.style.format("{:.4f}"), width='stretch')
                
    except Exception as e:
        st.error(f"ERROR EN CÁLCULO: {str(e)}")
        st.info("Verifique que la matriz sea no singular y adecuada para el método seleccionado.")

if __name__ == "__main__":
    main()