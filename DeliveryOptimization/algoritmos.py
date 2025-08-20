import numpy as np
import pandas as pd
import math
import random
from IPython.display import clear_output
import matplotlib.pyplot as plt
import plotly.express as px
from time import sleep
import plotly.graph_objects as go
import colorsys
import copy
import statistics


############################
### FUNCIONES AUXILIARES ###
############################

## Funcion que mide la distancia entre dos coordenadas de longitud y latitud

def haversine(coord1, coord2):
  phi_1, lambda_1 = coord1[0], coord1[1]
  phi_2, lambda_2 = coord2[0], coord2[1]

  R = 6371e3

  delta_phi = abs(phi_1 - phi_2)
  delta_lambda = abs(lambda_1 - lambda_2)

  a = math.sin(math.radians(delta_phi / 2))**2 + math.cos(math.radians(phi_1))*math.cos(math.radians(phi_2))*math.sin(math.radians(delta_lambda / 2))**2
  c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

  d = (R*c)/1000
  return d

## Funcion que calcula el tiempo de un recorrido

def tiempo_de_recorrido(coord1, coord2, velocidad):
    distancia = haversine(coord1, coord2)
    return distancia / velocidad 

def generar_coordenadas_aleatorias(rest, num_de_coords, latitud_inv = (39.428, 39.505), longitud_inv = (-0.431, -0.3)):
    coords_dic = {'Restaurante 1': rest.ubicacion}
    tuplas_coords = set()
    
    while len(tuplas_coords) < num_de_coords:
        latitud = random.uniform(latitud_inv[0], latitud_inv[1])
        longitud = random.uniform(longitud_inv[0], longitud_inv[1])
        coord_tuple = (latitud, longitud)
        tuplas_coords.add(coord_tuple)
    
    tuplas_coords = list(tuplas_coords)

    for c in range(num_de_coords):
        coords_dic[f'Pedido_{c}'] = tuplas_coords[c]
    return coords_dic


#######################################
### CLASES REPARTIDOR Y RESTAURANTE ###
#######################################

class Restaurante:
    def __init__(self, ubicacion):
        self.ubicacion = ubicacion

class DeliveryPlan():
    def __init__(self, restaurante, ubicacion, recorrido):
        self.restaurante = restaurante
        self.ubicacion = [ubicacion]
        self.latitud = ubicacion[0]
        self.longitud = ubicacion[1]
        self.recorrido = recorrido
        self.pedidos = list(self.recorrido.keys())
        
        self.rutas = {}
        for pedido_1 in self.recorrido.keys():
            self.rutas[pedido_1] = {}
            for pedido_2 in self.recorrido.keys():
                if pedido_2 != pedido_1:
                    self.rutas[pedido_1][pedido_2] = haversine(self.recorrido[pedido_1], self.recorrido[pedido_2])

        self.df = (pd.DataFrame(self.recorrido)).transpose()
        self.df.columns = ['latitude', 'longitude']
        self.image_path = './valencia.png'

    def pintar_estado(self, estado, colores):
        fig = go.Figure()

        fig.update_layout(
            images=[dict(
                source=self.image_path,
                xref="paper", yref="paper",
                x=0, y=1,  
                sizex=1, sizey=1,
                xanchor="left", yanchor="top",
                sizing="stretch",  
                opacity=0.2,  
                layer="below" 
            )]
        )

        fig.add_trace(go.Scatter(
            x=self.df['longitude'],
            y=self.df['latitude'],
            mode='markers',
            marker=dict(size=10, color='#a1a5a1'),  
            text=list(self.df.index),
            hoverinfo='text',
            showlegend=False  
        ))

        for idx, camino in enumerate(estado):
            for i in range(len(camino) - 1):
                long_ = [self.df.loc[camino[i]]['longitude'], self.df.loc[camino[i+1]]['longitude']]
                lati = [self.df.loc[camino[i]]['latitude'], self.df.loc[camino[i+1]]['latitude']]
                Marker = dict(size=10, color=colores[idx]) 
                if i == 0:
                    legend_bool = True
                else:
                    legend_bool = False
                fig.add_trace(go.Scatter(
                    x=long_,
                    y=lati,
                    mode='lines+markers',
                    marker=Marker,
                    text=[camino[i], camino[i+1]],
                    hoverinfo='text',
                    name = f'Repartidor {idx + 1}',
                    showlegend = legend_bool
                ))

        first_node_first_path = estado[0][0]
        fig.add_trace(go.Scatter(
            x=[self.df.loc[first_node_first_path]['longitude']],
            y=[self.df.loc[first_node_first_path]['latitude']],
            mode='markers',
            marker=dict(size=11, color='#000000'), 
            text=[first_node_first_path],
            hoverinfo='text',
            showlegend = False  
        ))

        fig.update_layout(
            margin={'l': 0, 't': 0, 'b': 0, 'r': 0},
            width=900,
            height=600,
            xaxis=dict(range=[-0.432, -0.29], showgrid=False, zeroline=False), # longitud
            yaxis=dict(range=[39.42, 39.51], showgrid=False, zeroline=False) #latitud
        )

        fig.show()

    def pintar_caminos(self, caminos):
        colores = self.generar_colores(len(caminos))
        
        estado = caminos
        self.pintar_estado(estado, colores)

    def generar_colores(self, num_colores):
        colores = []
        for i in range(num_colores):
            hue = i / num_colores 
            rgb = colorsys.hls_to_rgb(hue, 0.6, 1)
            color_hex = '#%02x%02x%02x' % (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))
            colores.append(color_hex)
        return colores


###########################################
### ALGORITMO GENETICO PARA RUTA OPTIMA ###
###########################################

## Generar Poblacion (cromosomas)

def generar_rutas(num_de_coords):
   cromosoma = list(range(1, num_de_coords))
   random.shuffle(cromosoma)
   return cromosoma

def inicializar_poblacion(num_de_poblacion, num_de_coords):
   poblacion = [generar_rutas(num_de_coords) for x in range(num_de_poblacion)]
   return poblacion


## Selección

### Funcion de Fitness

def fitness(cromosoma, coords, velocidad, t_limite, penalidad = 0.01):
    t_total = 0
    actual_ubicacion_indx = 0
    entregas_a_tiempo = 0
    for g in range(len(cromosoma)):
        prox_ubicacion_indx = cromosoma[g]
        t_viaje = tiempo_de_recorrido(coords[actual_ubicacion_indx], coords[prox_ubicacion_indx], velocidad)
        if (t_total + t_viaje) > t_limite:
            t_total += t_viaje * (1/penalidad)
        else:
            t_total += t_viaje
            entregas_a_tiempo += 1
        actual_ubicacion_indx = prox_ubicacion_indx

    return 1 / t_total, entregas_a_tiempo/len(cromosoma)


### Metodo de seleccion basado en el fitness

def seleccion_ruleta(poblacion, fitnesses, elite_size):
    t_fitness = sum(fitnesses)
    probas_de_seleccion = [f / t_fitness for f in fitnesses]
    return random.choices(poblacion, weights = probas_de_seleccion, k = elite_size)

def seleccion_elitista(poblacion, fitnesses, elite_size):
    poblacion_ordenada = [x for _, x in sorted(zip(fitnesses, poblacion), reverse=True)]
    poblacion_elitista = poblacion_ordenada[:elite_size]
    return poblacion_elitista

def seleccion_torneo(poblacion, fitnesses, elite_size):
    seleccionados = []
    for _ in range(elite_size-1):
        torneo = random.sample(list(zip(poblacion, fitnesses)), elite_size // 4)
        ganador = max(torneo, key=lambda x: x[1])
        seleccionados.append(ganador[0])
    return seleccionados

def seleccion_ruleta_optimizada(poblacion, fitnesses, elite_size):
    total_fitness = sum(fitnesses)
    pointers = [i * total_fitness / elite_size for i in range(elite_size)]
    cumulative_fitness = np.cumsum(fitnesses)
    
    selected = []
    for p in pointers:
        i = np.searchsorted(cumulative_fitness, p)
        selected.append(poblacion[i])
    
    return selected

def seleccion_rango_optimizada(poblacion, fitnesses, elite_size):
    ranked_poblacion = sorted(zip(poblacion, fitnesses), key=lambda x: x[1])
    num_individuals = len(ranked_poblacion)
    
    ranks = np.arange(1, num_individuals + 1)
    probas_de_seleccion = ranks / ranks.sum()

    seleccionados = random.choices([ind[0] for ind in ranked_poblacion], weights=probas_de_seleccion, k=elite_size)
    return seleccionados

## Cruce (crossover)

def generar_hijo(hijo, padre):
    hijo_indx = 0
    for g in padre:
        if g not in hijo:
            while hijo[hijo_indx] != -1:
                hijo_indx += 1
            hijo[hijo_indx] = g

def cruce(padre1, padre2):
    inicio, fin = sorted([random.randint(0, len(padre1) - 1) for x in range(2)])

    hijo1 = [-1] * len(padre1)
    hijo2 = [-1] * len(padre2)

    hijo1[inicio:fin] = padre1[inicio:fin]
    hijo2[inicio:fin] = padre2[inicio:fin]

    generar_hijo(hijo1, padre2)
    generar_hijo(hijo2, padre1)

    return hijo1, hijo2


## Mutación

def mutacion(cromosoma, ratio_mutacion = 0.01):
    for a in range(len(cromosoma)):
        if random.random() < ratio_mutacion:
            b = random.randint(0, len(cromosoma) - 1)
            cromosoma[a], cromosoma[b] = cromosoma[b], cromosoma[a]
    return cromosoma


## Reemplazo (nueva poblacion)

def reemplazo_poblacion(poblacion, fitnesses, metodo_seleccion, elite_size, ratio_mutacion=0.01):
    nueva_poblacion = []

    if metodo_seleccion == 'elitista':
        elite_individuos = seleccion_elitista(poblacion, fitnesses, elite_size)
    elif metodo_seleccion == 'ruleta':
        elite_individuos = seleccion_ruleta_optimizada(poblacion, fitnesses, elite_size)
    elif metodo_seleccion == 'torneo':
        elite_individuos = seleccion_torneo(poblacion, fitnesses, elite_size)
    elif metodo_seleccion == 'rango':
        elite_individuos = seleccion_rango_optimizada(poblacion, fitnesses, elite_size)
    else:
        print('Método de selección invalido')
        return None

    nueva_poblacion.extend(elite_individuos)

    while len(nueva_poblacion) < len(poblacion):
        padre1, padre2 = seleccion_ruleta(poblacion, fitnesses, 2)
        hijo1, hijo2 = cruce(padre1, padre2)
        hijo1_mutado = mutacion(hijo1, ratio_mutacion)
        hijo2_mutado = mutacion(hijo2, ratio_mutacion)
        
        nueva_poblacion.extend([hijo1_mutado, hijo2_mutado])

    return nueva_poblacion[:len(poblacion)]


## Convergencia (verificar condicion de parada)

def verificar_convergencia(fits, epsilon):
    res = True
    for f1 in fits:
        for f2 in fits:
            if f2 != f1:
                res = abs(f1 - f2) < epsilon
                if not res:
                    return res
    return res


# Algoritmo Genetico Para Ruta de Menor Tiempo (loop)

def algoritmo_genetico(poblacion, coords, velocidad, t_limite, metodo_seleccion, cond_conv = 5, epsilon = 1e-6, ratio_mutacion = 0.01, penalidad = 0.1, verbose = 0):
    fin = False
    g = 0
    max_fitnesses = []
    mejores_sols = []
    porcentajes = []
    while not fin:
        fitnesses_y_porcentajes = [fitness(cromosoma, coords, velocidad, t_limite, penalidad) for cromosoma in poblacion]
        fitnesses = [f[0] for f in fitnesses_y_porcentajes]  
        porcentajes_por_fitness = [f[1] for f in fitnesses_y_porcentajes] 

        mejor_fitness = max(fitnesses)
        max_fitnesses.append(mejor_fitness)

        mejor_cromosoma = poblacion[fitnesses.index(mejor_fitness)]
        mejores_sols.append(mejor_cromosoma)

        mejor_porcentaje = porcentajes_por_fitness[fitnesses.index(mejor_fitness)]
        porcentajes.append(mejor_porcentaje)

        if verbose:
            print(f"Generation {g} | Best fitness: {mejor_fitness} | Best time: {1/mejor_fitness} | Best route: {mejor_cromosoma}")
        
        poblacion = reemplazo_poblacion(poblacion, fitnesses, metodo_seleccion, len(poblacion) // 2, ratio_mutacion)
        if g > cond_conv:
            fin = verificar_convergencia(max_fitnesses[-cond_conv:], epsilon)
            if fin:
                if mejor_fitness != max(max_fitnesses):
                    poblacion = reemplazo_poblacion(poblacion, fitnesses, metodo_seleccion, len(poblacion) // 2, ratio_mutacion)
                    fin = False
        g += 1
        if g > 100:
            fin = True

    return mejores_sols, max_fitnesses, porcentajes, g

#####################################################
### ALGORITMO GENETICO PARA ASIGNACION DE PEDIDOS ###
#####################################################

# Inicializar poblacion de rutas optimas para particion

def generar_rutas2(cromosoma):
   cromosoma_copia = cromosoma[:]
   random.shuffle(cromosoma_copia)
   return cromosoma_copia

def inicializar_poblacion2(num_de_poblacion, cromosoma):
   poblacion = [generar_rutas2(cromosoma) for x in range(num_de_poblacion)]
   return poblacion

# Generar particiones (cromosomas)

def generar_particiones(num_de_coords, num_subsets):
    cromosoma = [random.randint(0, num_subsets - 1) for _ in range(num_de_coords)]
    return cromosoma

# Funcion de fitness

def fitness_particiones(cromosoma, coords, velocidad, t_limite, num_de_poblacion, metodo_seleccion, penalidad=0.1):
    num_subsets = max(cromosoma) + 1
    total_time = 0
    mejores_rutas = [] 
    porcentajes = []
    for subset in range(num_subsets):
        subset_indices = [i for i, v in enumerate(cromosoma) if v == subset]

        if len(subset_indices) < 2:
            total_time += 1000
            continue

        if 0 in subset_indices:
            subset_indices.remove(0)

        poblacion = inicializar_poblacion2(num_de_poblacion, subset_indices)
        poblacion = [[0] + p for p in poblacion]

        mejores_sols, max_fitnesses, porcentajes_particion, _ = algoritmo_genetico(poblacion, coords, velocidad, 
                                                            t_limite, metodo_seleccion, 
                                                            cond_conv=5, epsilon=1e-6, ratio_mutacion=0.01, 
                                                            penalidad=penalidad)

        best_fitness = max(max_fitnesses)
        mejor_ruta = mejores_sols[max_fitnesses.index(best_fitness)]

        total_time += 1 / best_fitness
        mejores_rutas.append((subset_indices, mejor_ruta))

        porcentajes.append(porcentajes_particion[max_fitnesses.index(best_fitness)])

    return 1 / total_time, mejores_rutas, porcentajes

# Crossover para particiones (cruce)

def cruce_particiones(padre1, padre2):
    assert len(padre1) == len(padre2)
    
    hijo1 = []
    hijo2 = []
    
    for i in range(len(padre1)):
        if random.random() < 0.5:
            hijo1.append(padre1[i])
            hijo2.append(padre2[i])
        else:
            hijo1.append(padre2[i])
            hijo2.append(padre1[i])
    
    return hijo1, hijo2

# Reemplazo de población para particiones

def reemplazo_poblacion_particiones(poblacion, fitnesses, metodo_seleccion, elite_size, ratio_mutacion=0.01):
    nueva_poblacion = []
    
    if metodo_seleccion == 'elitista':
        elite_individuos = seleccion_elitista(poblacion, fitnesses, elite_size)
    elif metodo_seleccion == 'ruleta':
        elite_individuos = seleccion_ruleta_optimizada(poblacion, fitnesses, elite_size)
    elif metodo_seleccion == 'torneo':
        elite_individuos = seleccion_torneo(poblacion, fitnesses, elite_size)
    elif metodo_seleccion == 'rango':
        elite_individuos = seleccion_rango_optimizada(poblacion, fitnesses, elite_size)
    else:
        print('Método de selección invalido')
        return None

    nueva_poblacion.extend(elite_individuos)

    while len(nueva_poblacion) < len(poblacion):
        padre1, padre2 = seleccion_ruleta(poblacion, fitnesses, 2)
        hijo1, hijo2 = cruce_particiones(padre1, padre2) 
        hijo1_mutado = mutacion(hijo1, ratio_mutacion)
        hijo2_mutado = mutacion(hijo2, ratio_mutacion)
        
        nueva_poblacion.extend([hijo1_mutado, hijo2_mutado])

    return nueva_poblacion[:len(poblacion)]

# Algoritmo Genetico para particiones

def algoritmo_genetico_particiones(coords, velocidad, t_limite, num_de_poblacion, num_de_poblacion_particiones, num_subsets, metodo_seleccion, cond_conv=5, epsilon=1e-6, ratio_mutacion=0.01, penalidad=0.1, verbose=0):
    print('start')
    poblacion = [generar_particiones(len(coords), num_subsets) for _ in range(num_de_poblacion_particiones)]
    fin = False
    g = 0
    max_fitnesses = []
    mejores_sols_part = []
    mejores_sols_rutas = []
    porcentajes = []
    
    while not fin:
        fitnesses_y_rutas_y_porcentajes = [fitness_particiones(cromosoma, coords, velocidad, t_limite, num_de_poblacion, metodo_seleccion, penalidad) for cromosoma in poblacion]
        fitnesses = [f[0] for f in fitnesses_y_rutas_y_porcentajes]
        rutas_por_fitness = [f[1] for f in fitnesses_y_rutas_y_porcentajes]
        porcentajes_por_fitness = [f[2] for f in fitnesses_y_rutas_y_porcentajes]

        mejor_fitness = max(fitnesses)
        max_fitnesses.append(mejor_fitness)

        mejor_cromosoma = poblacion[fitnesses.index(mejor_fitness)]
        mejores_sols_part.append(mejor_cromosoma)

        mejor_ruta = rutas_por_fitness[fitnesses.index(mejor_fitness)]
        mejores_sols_rutas.append(mejor_ruta)

        porcentajes.append(porcentajes_por_fitness[fitnesses.index(mejor_fitness)])
        
        if verbose:
            print(f"Generation {g} | Best partition fitness: {mejor_fitness} | Best partition: {mejor_cromosoma}")
        
        poblacion = reemplazo_poblacion_particiones(poblacion, fitnesses, metodo_seleccion, len(poblacion) // 2, ratio_mutacion)
        
        if g > cond_conv:
            fin = verificar_convergencia(max_fitnesses[-cond_conv:], epsilon)
            if fin:
                print('end')
        
        g += 1
        if g > 300:
            fin = True
            print('end')
    
    return mejores_sols_part, mejores_sols_rutas, max_fitnesses, porcentajes, g


#######################################
### ALGORITMO ENFRIAMIENTO SIMULADO ###
#######################################

def fitness_sa(sol, coords, velocidad, t_limite, penalidad):
    num_subsets = len(sol)
    total_time = 0
    porcentajes = []
    for s in range(num_subsets):
        porcentajes_ruta = []
        ruta = sol[s]
        if len(ruta) < 2:
            total_time += 1000
            continue
        fit_ruta, porcentaje_ruta = fitness(ruta, coords, velocidad, t_limite, penalidad)
        total_time += 1/fit_ruta
        porcentajes.append(porcentaje_ruta)

    return 1/total_time, porcentajes


def generar_ruta_optima(ruta, coords, velocidad, t_limite):
    metodo_seleccion = 'elitista'
    num_de_poblacion = 100
    poblacion = inicializar_poblacion2(num_de_poblacion, ruta)
    sols, fitnesses, _, _ =  algoritmo_genetico(poblacion, coords, velocidad, 
                                                            t_limite, metodo_seleccion, 
                                                            cond_conv=10, epsilon=1e-5, ratio_mutacion=0.01, 
                                                            penalidad=0.01)
    max_fit = max(fitnesses)
    best_sol_final = sols[fitnesses.index(max_fit)]
    return best_sol_final


def generar_vecinos(sol : list[list], metodo_vecinos, coords, velocidad, t_limite):
    sol_vecina = []

    if metodo_vecinos == 'random':
        sol_copy = copy.deepcopy(sol)
        rut1, rut2 = random.sample(sol_copy, k = 2)
        sol_vecina.extend([rut for rut in sol_copy if rut != rut1 and rut != rut2])
        
        pedido1 = random.choice(rut1)
        pedido2 = random.choice(rut2)
        rut1.remove(pedido1)
        rut2.remove(pedido2)
        rut1.append(pedido2)
        rut2.append(pedido1)
        
        new_rut1 = generar_ruta_optima(rut1, coords, velocidad, t_limite)
        new_rut2 = generar_ruta_optima(rut2, coords, velocidad, t_limite)
        sol_vecina.extend([new_rut1, new_rut2])

    elif metodo_vecinos == 'proximity':
        sol_copy = copy.deepcopy(sol)
        closest_pair = None
        min_tiempo = float('inf')

        sol_tiempos = [1/fitness(rut, coords, velocidad, t_limite, 0.01)[0] for rut in sol_copy]
        median_tiempos = statistics.median(sol_tiempos)
        sol_subset_mayor = [rut for i, rut in enumerate(sol_copy) if sol_tiempos[i] >= median_tiempos]
        rut1 = random.choice(sol_subset_mayor)

        times1 = [tiempo_de_recorrido(coords[rut1[i]], coords[rut1[i+1]], velocidad) for i in range(len(rut1)-1)]
        pedido1 = rut1[times1.index(max(times1))+1]
        for rut2 in sol_copy:
            if rut1 != rut2:
                for pedido2 in rut2:
                    t_rec = tiempo_de_recorrido(coords[pedido1], coords[pedido2], velocidad)
                    if t_rec < min_tiempo:
                        min_tiempo = t_rec
                        closest_pair = (pedido1, pedido2, rut1, rut2)
        

        pedido1, pedido2, rut1, rut2 = closest_pair
        sol_vecina.extend([rut for rut in sol_copy if rut != rut1 and rut != rut2])
        fits = [1/fitness(rut, coords, velocidad, t_limite, 0.01)[0] for rut in [rut1, rut2]]
        rut_min_tiempo = [rut1, rut2][fits.index(min(fits))]
        if rut_min_tiempo == rut1:
            rut2.remove(pedido2)
            rut1.append(pedido2)
        else:
            rut1.remove(pedido1)
            rut2.append(pedido1)

        new_rut1 = generar_ruta_optima(rut1, coords, velocidad, t_limite)
        new_rut2 = generar_ruta_optima(rut2, coords, velocidad, t_limite)
        sol_vecina.extend([new_rut1, new_rut2])
    else:
        print('Método de vecinos invalido')
        return None

    return sol_vecina


def enfriamiento_simulado(coords, sol_inicial, temp_inicial, modo_enfriamiento, metodo_vecinos, ratio_enfriamiento, epsilon, velocidad, t_limite, penalidad, verbose = 0):
    i = 0
    fin = False
    sol_actual = sol_inicial
    sol_mejor = sol_actual
    temp = temp_inicial
    all_fitnesses = []
    while not fin:
        sol_nueva = generar_vecinos(sol_actual, metodo_vecinos, coords, velocidad, t_limite)
        f_actual, _ = fitness_sa(sol_actual, coords, velocidad, t_limite, penalidad)
        f_nueva, _ = fitness_sa(sol_nueva, coords, velocidad, t_limite, penalidad)
        if f_nueva > f_actual:
            sol_actual = sol_nueva
            f_mejor, _ = fitness_sa(sol_mejor, coords, velocidad, t_limite, penalidad)
            if f_nueva > f_mejor:
                sol_mejor = sol_nueva
        else:
            prob = np.exp((f_nueva - f_actual)/temp)
            sol_actual = random.choices([sol_actual, sol_nueva], weights = [1-prob, prob], k = 1)[0]
        
        if modo_enfriamiento == 'lineal':
            temp -= ratio_enfriamiento
            if temp <= 0:
                fin = True
        elif modo_enfriamiento == 'geometrico':
            temp *= ratio_enfriamiento
            if temp <= epsilon:
                fin = True
        elif modo_enfriamiento == 'logaritmico':
            new_temp = temp/(1 + temp*ratio_enfriamiento)
            temp = new_temp
            if temp <= epsilon:
                fin = True
        else:
            print('Modo de enfriamiento invalido')
            return None
        f_mejor, _ = fitness_sa(sol_mejor, coords, velocidad, t_limite, penalidad)
        all_fitnesses.append(f_mejor)
        if verbose:
            print(f"Iteracion {i} | Temp: {temp} | Best fitness: {f_mejor} | Best sol: {sol_mejor}")
        i += 1

    _, porcentajes_mejor = fitness_sa(sol_mejor, coords, velocidad, t_limite, penalidad)
    return sol_mejor, porcentajes_mejor, all_fitnesses, i