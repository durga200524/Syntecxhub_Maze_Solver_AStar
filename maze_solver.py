import heapq
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

Position = Tuple[int, int]
Grid = List[List[int]]  # 0 = open path, 1 = wall


def manhattan(a: Position, b: Position) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a: Position, b: Position) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def get_neighbors(grid: Grid, pos: Position) -> List[Position]:
    rows, cols = len(grid), len(grid[0])
    r, c = pos
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right
    neighbors = []
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
            neighbors.append((nr, nc))
    return neighbors


def reconstruct_path(came_from: Dict[Position, Position], current: Position) -> List[Position]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def a_star(
    grid: Grid,
    start: Position,
    goal: Position,
    heuristic: Callable[[Position, Position], float] = manhattan,
) -> Tuple[Optional[List[Position]], List[Position]]:
    """Returns (shortest_path, explored_order). shortest_path is None if unreachable."""
    if not grid or not grid[0]:
        raise ValueError("Grid cannot be empty.")
    if grid[start[0]][start[1]] == 1 or grid[goal[0]][goal[1]] == 1:
        return None, []

    # Priority queue holds (f_score, tie_breaker, position)
    open_set: List[Tuple[float, int, Position]] = []
    counter = 0
    heapq.heappush(open_set, (heuristic(start, goal), counter, start))

    came_from: Dict[Position, Position] = {}
    g_score: Dict[Position, float] = {start: 0.0}
    closed_set = set()
    explored_order: List[Position] = []

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current in closed_set:
            continue
        closed_set.add(current)
        explored_order.append(current)

        if current == goal:
            return reconstruct_path(came_from, current), explored_order

        for neighbor in get_neighbors(grid, current):
            if neighbor in closed_set:
                continue
            tentative_g = g_score[current] + 1.0
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                counter += 1
                heapq.heappush(open_set, (f_score, counter, neighbor))

    return None, explored_order


def bfs(
    grid: Grid, start: Position, goal: Position
) -> Tuple[Optional[List[Position]], List[Position]]:
    """Breadth-First Search for baseline comparison against A*."""
    if not grid or not grid[0]:
        raise ValueError("Grid cannot be empty.")
    if grid[start[0]][start[1]] == 1 or grid[goal[0]][goal[1]] == 1:
        return None, []

    queue = deque([start])
    visited = {start}
    came_from: Dict[Position, Position] = {}
    explored_order: List[Position] = []

    while queue:
        current = queue.popleft()
        explored_order.append(current)

        if current == goal:
            return reconstruct_path(came_from, current), explored_order

        for neighbor in get_neighbors(grid, current):
            if neighbor not in visited:
                visited.add(neighbor)
                came_from[neighbor] = current
                queue.append(neighbor)

    return None, explored_order


def print_maze_console(
    grid: Grid,
    start: Position,
    goal: Position,
    path: Optional[List[Position]] = None,
    explored: Optional[List[Position]] = None,
) -> None:
    path_set = set(path) if path else set()
    explored_set = set(explored) if explored else set()

    print("\nMaze View (S=Start, G=Goal, #=Wall, *=Path, .=Explored):")
    for r, row in enumerate(grid):
        line = []
        for c, val in enumerate(row):
            pos = (r, c)
            if pos == start:
                line.append("S")
            elif pos == goal:
                line.append("G")
            elif val == 1:
                line.append("#")
            elif pos in path_set:
                line.append("*")
            elif pos in explored_set:
                line.append(".")
            else:
                line.append(" ")
        print(" ".join(line))


def plot_maze(
    grid: Grid,
    start: Position,
    goal: Position,
    path: Optional[List[Position]],
    explored: List[Position],
    title: str = "A* Maze Solver",
) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        print("\n[Info] Matplotlib not installed. Showing console view only.")
        print("       Run 'pip install matplotlib' to enable visual plots.")
        return

    rows, cols = len(grid), len(grid[0])
    # 0=open(white), 1=wall(black), 2=explored(light blue), 3=path(gold), 4=start(green), 5=goal(red)
    display = [[1 if grid[r][c] == 1 else 0 for c in range(cols)] for r in range(rows)]

    for r, c in explored:
        if display[r][c] == 0:
            display[r][c] = 2

    if path:
        for r, c in path:
            display[r][c] = 3

    display[start[0]][start[1]] = 4
    display[goal[0]][goal[1]] = 5

    cmap = ListedColormap(["#FFFFFF", "#1F2937", "#93C5FD", "#F59E0B", "#10B981", "#EF4444"])
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(display, cmap=cmap, vmin=0, vmax=5)

    ax.set_xticks([x - 0.5 for x in range(1, cols)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, rows)], minor=True)
    ax.grid(which="minor", color="#D1D5DB", linestyle="-", linewidth=1)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)

    plt.tight_layout()
    plt.show()


def main() -> None:
    # 0 = open path, 1 = wall
    maze_solvable: Grid = [
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 0, 1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 1, 0, 1, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0, 1, 0],
    ]
    start = (0, 0)
    goal = (9, 9)

    print("=== 1. Solvable Maze Benchmark ===")
    for name, fn in [
        ("A* (Manhattan)", lambda g, s, t: a_star(g, s, t, manhattan)),
        ("A* (Euclidean)", lambda g, s, t: a_star(g, s, t, euclidean)),
        ("BFS (Baseline)", bfs),
    ]:
        path, explored = fn(maze_solvable, start, goal)
        length = len(path) - 1 if path else "Unreachable"
        print(f"{name:16} | Path Length: {length} | Nodes Explored: {len(explored)}")

    astar_path, astar_explored = a_star(maze_solvable, start, goal, manhattan)
    print_maze_console(maze_solvable, start, goal, astar_path, astar_explored)

    # 2. Unreachable test case
    print("\n=== 2. Unreachable Maze Test ===")
    maze_blocked: Grid = [
        [0, 0, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 0],
    ]
    b_path, b_explored = a_star(maze_blocked, (0, 0), (2, 3), manhattan)
    if b_path is None:
        print(f"Result: No path found (goal unreachable). Nodes explored: {len(b_explored)}")
    print_maze_console(maze_blocked, (0, 0), (2, 3), b_path, b_explored)

    # Show Matplotlib window for the solvable maze
    plot_maze(
        maze_solvable,
        start,
        goal,
        astar_path,
        astar_explored,
        title=f"A* (Manhattan) | Path Length: {len(astar_path) - 1 if astar_path else 0} | Explored: {len(astar_explored)}",
    )


if __name__ == "__main__":
    main()