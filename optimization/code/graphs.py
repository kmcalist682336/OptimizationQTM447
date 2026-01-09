import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_simple_graph(nodes, edges, title="Computational Graph"):
    """
    Draw a simple node-edge diagram using matplotlib.
    nodes: dict {name: (x, y)}
    edges: list of (start_node, end_node, label)
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title(title)
    ax.set_xlim(-1, 10)
    ax.set_ylim(-1, 10)
    ax.axis('off')
    
    # Draw nodes
    for name, (x, y) in nodes.items():
        ax.add_patch(patches.Rectangle((x-0.5, y-0.5), 1, 1, fill=True, color='lightblue', alpha=0.5))
        ax.text(x, y, name, ha='center', va='center', fontsize=12, fontweight='bold')
        
    # Draw edges
    for start, end, label in edges:
        x1, y1 = nodes[start]
        x2, y2 = nodes[end]
        
        # Adjust start/end to be on the edge of the box
        # Simple approximation
        
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
        
        # Label
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        ax.text(mid_x, mid_y + 0.2, label, ha='center', fontsize=10, color='red')
        
    return fig

def create_logistic_graph():
    nodes = {
        'X': (0, 8), 'w': (2, 8), 'b': (4, 8),
        'z': (2, 6),
        'p': (2, 4),
        'L': (2, 2)
    }
    edges = [
        ('X', 'z', 'matmul'),
        ('w', 'z', 'matmul'),
        ('b', 'z', 'add'),
        ('z', 'p', 'sigmoid'),
        ('p', 'L', 'BCE')
    ]
    return draw_simple_graph(nodes, edges, "Binary Logistic Graph")
