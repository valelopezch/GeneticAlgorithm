# Genetic Algorithms Projects

This repository contains two projects developed for the **MIARFID Master at Universitat Politècnica de València**, applying **Genetic Algorithms (GA)** to different optimization problems.  
The reports are in **Spanish**, but this README provides a full summary in English.

---

## 📂 Projects

### 1. Delivery System Optimization (Metaheuristics)
- **Report:** [`Informe_proyecto_TIA.pdf`](./Informe_proyecto_TIA.pdf) (Spanish)  
- **Goal:** Optimize the logistics of a food delivery service by assigning orders to couriers and determining optimal delivery routes.  
- **Problem Setup:**  
  - 1 central restaurant, 50 random delivery orders (latitude/longitude coordinates).  
  - Objective: minimize total delivery time while respecting a delivery time limit per order.  
  - Constraints:  
    - Penalty if orders exceed the time limit.  
    - Couriers must deliver at least 2 orders.  

- **Approach:**  
  - Implemented a **nested GA** without external libraries:  
    - GA for route optimization per courier.  
    - GA for partitioning orders across couriers.  
  - **Fitness function:** inverse of total delivery time (penalized for late deliveries).  
  - **Operators:** elitist/tournament selection, crossover, mutation, population replacement.  
  - Compared with **Simulated Annealing (SA)** for efficiency and solution quality.  

- **Key Experiments:**  
  - Variation of mutation rate, penalty factor, speed, delivery time limit.  
  - Effect of population size and number of couriers (4–8).  
  - Comparison of neighbor-generation methods in SA (random vs proximity).  
  - Cooling schedules: linear, geometric, logarithmic.  

- **Results:**  
  - Best GA solutions found with 5 couriers.  
  - SA proved more efficient, finding equal or better solutions with lower computational cost.  
  - GA required larger populations and more iterations (up to 300 generations).  
  - For 4 couriers, no feasible solution was found within the time constraints.  

---

### 2. Catan Probability Optimization (GA + DEAP + AWS)
- **Report:** [`Lab1_HAIA.pdf`](./Lab1_HAIA.pdf) (Spanish)  
- **Goal:** Optimize the probability distribution of different agents in the board game **Catan**, to maximize performance in simulated matches.  
- **Implementation:**  
  - Python with **DEAP** (Distributed Evolutionary Algorithms in Python).  
  - Each individual encodes a probability distribution (generated with Dirichlet).  
  - Evaluation: simulate multiple Catan games with agents chosen according to probabilities.  
  - Selection: tournament, roulette, elitist.  
  - Crossover: weighted blend (`cxBlend`).  
  - Mutation: swap probabilities between high- and low-probability agents.  
  - Parallelized simulations using `ProcessPoolExecutor` (multi-core CPU).  

- **AWS Integration:**  
  - Repository cloned into an AWS SageMaker Lab instance.  
  - Experiments executed on cloud CPU resources.  
  - Local experiments executed on a 12-core CPU for comparison.  

- **Results:**  
  - Best fitness (0.885) obtained by fixing the player’s position as first in the game.  
  - Some agents consistently emerged as superior across experiments (e.g., CarlesZaidaAgent, SigmaAgent).  
  - Annealing strategies for opponent selection improved exploration and robustness.  

---

## 🛠️ Technologies Used

- **Python**  
- **DEAP** (Genetic Algorithms framework)  
- **NumPy, Pandas**  
- **Matplotlib / Plotly** (visualization)  
- **concurrent.futures** (parallel simulations)  
- **AWS SageMaker Lab**  

---

## 👩‍💻 Author

**Ana Valentina López Chacón**  
Master in Artificial Intelligence, Pattern Recognition and Digital Imaging (MIARFID)  
Universitat Politècnica de València  

---

## 📎 References

- Chopard, B., & Tomassini, M. (2018). *An Introduction to Metaheuristics for Optimization.*  
- DEAP Documentation: [https://deap.readthedocs.io](https://deap.readthedocs.io)  
- EXISTING formulations of Simulated Annealing and GA operators from classic literature.  

---

