"""
Bengaluru Ola — Cost-Effective Sequential Route Search (CSV version)
=====================================================================
Same logic as bengaluru_route_search.py, but reads from 4 plain CSV files
instead of the Excel workbook, and uses a single flat trip-distance
constant instead of a per-OD-pair distance lookup (since the per-pair
distances were all close to the overall average anyway).

FILES NEEDED (put all 4 in the same folder as this script):
  1. mapping.csv             -> columns: Node, No, Node_ID
  2. adjacency_matrix.csv     -> columns: Source_id, 0, 1, 2, ..., 49 (+ extra
                                  junk columns like "(empty)"/"Total Result"
                                  which this script ignores)
  3. pp_matrix.csv            -> columns: Timestamp, Area-1, Area-2, ... (+
                                  extra junk columns like "(blank)"/"Grand Total"
                                  which this script ignores)
  4. avg_values_per_node.csv  -> columns: Row Labels, Average of Booking Value,
                                  Average of Ride Distance, Count of Source_id
"""

import pandas as pd
import networkx as nx

# ---------------------------------------------------------------------
# SETTINGS — tweak these
# ---------------------------------------------------------------------
FUEL_COST_PER_KM = 6.0        # INR per km, calibrate to local cost
SEARCH_DEPTH = 4              # max number of region-hops in a route
TOP_K_NEIGHBORS = 3           # how many top destinations form each node's edges
AVG_TRIP_DISTANCE_KM = 25.8   # flat distance used for every hop (from your data)

# ---------------------------------------------------------------------
# Multi-driver allocation table
# ---------------------------------------------------------------------
from collections import defaultdict

destination_count = defaultdict(int)


# ---------------------------------------------------------------------
# STEP 1: Load the Area-name <-> Node_ID mapping
# ---------------------------------------------------------------------
def load_mapping(path="mapping.csv"):
    """
    Returns a dict like {'Area-1': 0, 'Area-2': 1, ...}
    """
    df = pd.read_csv(path)
    mapping = {}
    for _, row in df.iterrows():
        area_name = row["Node"]
        node_id = row["Node_ID"]
        if pd.isna(area_name) or pd.isna(node_id):
            continue
        mapping[str(area_name)] = int(node_id)
    return mapping


# ---------------------------------------------------------------------
# STEP 2: Build the OD-flow graph from the adjacency matrix
# ---------------------------------------------------------------------
def build_od_graph(path="adjacency_matrix.csv", top_k=TOP_K_NEIGHBORS):
    
    """
    Returns a directed graph: node i -> node j if j is among i's top_k
    most-frequent historical destinations.
    """
    df = pd.read_csv(path)

    # The destination columns are named "0","1","2",...,"49". Keep only
    # columns whose names are plain integers (this drops junk columns
    # like "(empty)" or "Total Result").
    dest_cols = [c for c in df.columns if c != "Source_id" and c.strip().lstrip("-").isdigit()]

    G = nx.DiGraph()
    for _, row in df.iterrows():
        src = row["Source_id"]
        if pd.isna(src):
            continue
        try:
            src = int(src)
        except ValueError:
            continue  # skips rows like "Total Result"

        G.add_node(src)

        # Pair up (destination_id, trip_count) for this source row
        counts = []
        for c in dest_cols:
            val = row[c]
            if pd.isna(val):
                continue
            counts.append((int(c), float(val)))

        # Sort by trip count, descending, and keep the top_k
        counts.sort(key=lambda x: x[1], reverse=True)
        for dest, cnt in counts[:top_k]:
            if dest != src and cnt > 0:
                G.add_edge(src, dest, trips=cnt)

    return G



# ---------------------------------------------------------------------
# STEP 3: Load per-region average fare (used as expected earning)
# ---------------------------------------------------------------------
def load_node_stats(path="average_values_per_node.csv"):
    """
    Returns a dict like {0: {'avg_fare': 1043.9}, 1: {'avg_fare': 1025.0}, ...}
    """
    df = pd.read_csv(path)
    stats = {}
    for _, row in df.iterrows():
        node_id = row["Row Labels"]
        if pd.isna(node_id):
            continue
        try:
            node_id = int(node_id)
        except ValueError:
            continue
        stats[node_id] = {"avg_fare": float(row["Average of Booking Value"])}
    return stats


# ---------------------------------------------------------------------
# STEP 4: Load pickup probability for one hour
#         (stand-in for GCN-LSTM prediction — see note in main section)
# ---------------------------------------------------------------------
def load_gcn_predictions(
        timestep=0,
        path="gcn_lstm_predictions.csv"):

    df = pd.read_csv(path)

    row = df.iloc[timestep]

    pickup_prob = {}

    for i in range(50):
        pickup_prob[i] = float(row[str(i)])

    return pickup_prob



    # ---------------------------------------------------------------------
# Dynamic capacity for each destination region
# ---------------------------------------------------------------------
def get_region_capacity(destination, pickup_prob):

    p = pickup_prob.get(destination, 0)

    if p >= 0.75:
        return 3

    elif p >= 0.50:
        return 2

    else:
        return 1

# ---------------------------------------------------------------------
# STEP 5: Enumerate candidate routes (depth-first search)
# ---------------------------------------------------------------------
def dfs_allpaths_iter(G, source, cutoff=SEARCH_DEPTH):
    visited = [source]
    stack = [iter(G.successors(source))]
    while stack:
        children = stack[-1]
        child = next(children, None)
        if child is None:
            stack.pop()
            visited.pop()
        elif len(visited) >= cutoff:
            yield list(visited)
            stack.pop()
            visited.pop()
        else:
            visited.append(child)
            stack.append(iter(G.successors(child)))
        yield list(visited)


# ---------------------------------------------------------------------
# STEP 6: Expected net profit of a route
# ---------------------------------------------------------------------
def calculate_total_earning(path, node_stats, pickup_prob):
    """
    For each hop (n -> m):
        expected_gain = avg_fare[m] * pickup_prob[m]
                         - FUEL_COST_PER_KM * AVG_TRIP_DISTANCE_KM * (1 - pickup_prob[m])
        contribution  = expected_gain * P(no pickup on earlier hops)
    Later hops are discounted by the probability that the driver hasn't
    already found a passenger on an earlier hop (Equation 1 in Liu et al. 2023).
    """
    total = 0.0
    p_no_pickup_yet = 1.0
    for n, m in zip(path[:-1], path[1:]):
        p_m = pickup_prob.get(m, 0.0)
        fare_m = node_stats.get(m, {}).get("avg_fare", 0.0)
        expected_gain = fare_m * p_m - FUEL_COST_PER_KM * AVG_TRIP_DISTANCE_KM * (1 - p_m)
        total += expected_gain * p_no_pickup_yet
        p_no_pickup_yet *= (1 - p_m)
    return total


# ---------------------------------------------------------------------
# STEP 7: Find the best route from a starting region
# ---------------------------------------------------------------------
def best_route(G, source, node_stats, pickup_prob, cutoff=SEARCH_DEPTH):

    best_score = float("-inf")
    best_path = [source]

    print("\n" + "="*60)
    print("ROUTE PROFIT EVALUATION")
    print("="*60)

    count = 1

    for path in dfs_allpaths_iter(G, source, cutoff):

        if len(path) < 2:
            continue

        if len(path) != len(set(path)):
            continue

        score = calculate_total_earning(path, node_stats, pickup_prob)

        print(
            f"Route {count}: "
            + " -> ".join([f"Area-{x+1}" for x in path])
            + f"   Profit = {score:.6f}"
        )

        count += 1

        if score > best_score:
            best_score = score
            best_path = path

    return best_score, best_path

def top3_routes(G, source, node_stats, pickup_prob, cutoff=SEARCH_DEPTH):

    routes = []

    # Generate all candidate routes
    for path in dfs_allpaths_iter(G, source, cutoff):

        if len(path) < 2:
            continue

        if len(path) != len(set(path)):
            continue

        score = calculate_total_earning(path, node_stats, pickup_prob)

        routes.append((score, path))

    # Sort by profit
    routes.sort(reverse=True, key=lambda x: x[0])

    # Keep only one route for each unique destination
    unique_routes = []
    visited_destinations = set()

    for score, path in routes:

        destination = path[-1]

        if destination not in visited_destinations:

            unique_routes.append((score, path))
            visited_destinations.add(destination)

        if len(unique_routes) == 3:
            break

    return unique_routes


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
if __name__ == "__main__":

    # --------------------------------------------------
    # Load Data
    # --------------------------------------------------
    mapping = load_mapping()
    G = build_od_graph()
    node_stats = load_node_stats()

    prediction_step = 0
    pickup_prob = load_gcn_predictions(
        timestep=prediction_step,
        path="gcn_lstm_predictions.csv"
    )

    # --------------------------------------------------
    # Print Graph Connections
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("TOP 3 HISTORICAL DESTINATIONS")
    print("=" * 60)

    for node in sorted(G.nodes()):

        print(f"\nArea-{node+1}")

        for nbr in G.successors(node):

            trips = G[node][nbr]["trips"]

            print(f"  -> Area-{nbr+1} (Trips: {int(trips)})")

    # --------------------------------------------------
    # Driver Inputs
    # --------------------------------------------------
    num_drivers = int(input("\nEnter number of drivers: "))

    drivers = []

    for i in range(num_drivers):

        area = input(
            f"Enter current region of Driver {i+1} (Example: Area-1): "
        )

        while area not in mapping:

            print("Invalid Region! Try Again.")

            area = input(
                f"Enter current region of Driver {i+1}: "
            )

        drivers.append(mapping[area])

    # --------------------------------------------------
    # Start Recommendation Cycle
    # --------------------------------------------------
    destination_count.clear()

    print("\n" + "=" * 60)
    print("MULTI-DRIVER ROUTE ALLOCATION")
    print("=" * 60)

    # --------------------------------------------------
    # Process Every Driver
    # --------------------------------------------------
    for driver_no, current_region in enumerate(drivers, start=1):

        print("\n" + "-" * 60)
        print(f"Driver {driver_no}")
        print(f"Starting Region : Area-{current_region+1}")

        top_routes = top3_routes(
            G,
            current_region,
            node_stats,
            pickup_prob
        )

        if len(top_routes) == 0:

            print("No valid routes found.")

            continue

        selected_route = None

        # ----------------------------------------------
        # Check candidate routes one by one
        # ----------------------------------------------
        for score, path in top_routes:

            destination = path[-1]

            probability = pickup_prob.get(destination, 0)

            capacity = get_region_capacity(
                destination,
                pickup_prob
            )

            print("\nCandidate Destination")
            print("------------------------------")
            print(f"Area                : Area-{destination+1}")
            print(f"Pickup Probability  : {probability:.3f}")
            print(f"Region Capacity     : {capacity}")
            print(f"Already Assigned    : {destination_count[destination]}")

            if destination_count[destination] < capacity:

                print("Status              : Available")
                print("Decision            : Selected")

                selected_route = (score, path)

                destination_count[destination] += 1

                break

            else:

                print("Status              : Full")
                print("Decision            : Checking Next Route")

        # ----------------------------------------------
        # If all routes are full
        # ----------------------------------------------
        if selected_route is None:

            score, path = top_routes[0]

            destination = path[-1]

            destination_count[destination] += 1

            selected_route = (score, path)

        score, path = selected_route

        print("\nAllocated Route")
        print(" -> ".join(f"Area-{x+1}" for x in path))

        print(f"Expected Profit : ₹{score:.2f}")

        print("\nCurrent Destination Counts")

        for region, count in destination_count.items():

            print(f"Area-{region+1} : {count} driver(s)")

    # --------------------------------------------------
    # Final Summary
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("FINAL DESTINATION ASSIGNMENTS")
    print("=" * 60)

    for region, count in destination_count.items():

        print(f"Area-{region+1} : {count} driver(s)")

    # --------------------------------------------------
    # Plot Graph
    # --------------------------------------------------
    import matplotlib.pyplot as plt

    pos = nx.spring_layout(G)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=500,
        arrows=True
    )

    plt.show()