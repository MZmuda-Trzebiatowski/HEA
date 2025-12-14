#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <climits>
#include <numeric>
#include <random>
#include <chrono>
#include <map>
#include <unordered_set>
#include <unordered_map>
#include <queue>
#include <set>

using namespace std;

struct Node
{
    int x, y, cost;
};

struct Move
{
    int delta = INT_MAX;
    int type = -1; // 0: V-E, 1: Swap, 2: 2-opt
    int i = -1;
    int j = -1;
};

vector<Node> read_instance(const string &fname)
{
    ifstream in(fname);
    if (!in)
    {
        cerr << "Error: cannot open file " << fname << "\n";
        exit(1);
    }

    vector<Node> nodes;
    string line;
    while (getline(in, line))
    {
        if (line.empty())
            continue;

        for (char &c : line)
        {
            if (c == ';')
                c = ' ';
        }

        stringstream ss(line);
        int x, y, cost;
        if (!(ss >> x >> y >> cost))
        {
            cerr << "Warning: could not parse line -> " << line << "\n";
            continue;
        }
        nodes.push_back({x, y, cost});
    }

    return nodes;
}

vector<vector<int>> compute_distance_matrix(const vector<Node> &nodes)
{
    int n = nodes.size();
    vector<vector<int>> d(n, vector<int>(n, 0));
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            if (i == j)
            {
                d[i][j] = 0;
                continue;
            }
            double dx = nodes[i].x - nodes[j].x;
            double dy = nodes[i].y - nodes[j].y;
            double eu = sqrt(dx * dx + dy * dy);
            d[i][j] = (int)round(eu);
        }
    }
    return d;
}

int tour_objective(const vector<int> &tour, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    int sum_d = 0;
    int m = tour.size();
    for (int i = 0; i < m; i++)
    {
        int a = tour[i];
        int b = tour[(i + 1) % m]; // wrap around
        sum_d += d[a][b];
    }
    int sum_cost = 0;
    for (int v : tour)
        sum_cost += nodes[v].cost;
    return sum_d + sum_cost;
}

// ------------------------------------ ASSIGNMENT 1&2 HEURISTICS ------------------------------------ //

vector<int> random_solution(int n, int k)
{
    vector<int> ids(n);
    iota(ids.begin(), ids.end(), 0);
    shuffle(ids.begin(), ids.end(), mt19937{random_device{}()});
    ids.resize(k);
    return ids;
}

vector<int> nn_end(int start_node, int k, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    int n = d.size();
    vector<char> used(n, false);
    vector<int> path;

    path.reserve(k);
    path.push_back(start_node);
    used[start_node] = true;

    while ((int)path.size() < k)
    {
        int best_node = -1;
        int best_delta = INT_MAX;
        int iidx = path.back();

        for (int cand = 0; cand < n; cand++)
        {
            if (used[cand])
                continue;

            int delta = d[iidx][cand] + nodes[cand].cost;

            if (delta < best_delta)
            {
                best_delta = delta;
                best_node = cand;
            }
        }
        if (best_node == -1)
            break;
        path.push_back(best_node);
        used[best_node] = true;
    }
    return path;
}

vector<int> nn_anypos(int start_node, int k, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    int n = d.size();
    vector<char> used(n, false);
    vector<int> path;
    path.reserve(k);

    path.push_back(start_node);
    used[start_node] = true;

    while ((int)path.size() < k)
    {
        int best_put_after_index = -1;
        int next_node = -1;
        int best_at_start_val = INT_MAX;

        // check for inserting at start
        for (int cand = 0; cand < n; cand++)
        {
            if (used[cand])
                continue;
            int val = d[cand][path[0]] + nodes[cand].cost;

            if (val < best_at_start_val)
            {
                best_at_start_val = val;
                next_node = cand;
            }
        }

        int best_nn = best_at_start_val;

        int c_size = (int)path.size();
        for (int i = 0; i < c_size; i++)
        {
            int best_next_node_locally = -1;
            int bnnl_min = INT_MAX;
            int put_after = path[i];
            int put_before = path[(i + 1) % c_size];

            for (int cand = 0; cand < n; cand++)
            {
                if (used[cand])
                    continue;
                int val = d[put_after][cand] + nodes[cand].cost + d[cand][put_before];
                if (i < ((i + 1) % c_size))
                {
                    val -= d[put_after][put_before];
                }

                if (val < bnnl_min)
                {
                    bnnl_min = val;
                    best_next_node_locally = cand;
                }
            }

            if (bnnl_min < best_nn)
            {
                best_nn = bnnl_min;
                next_node = best_next_node_locally;
                best_put_after_index = i;
            }
        }

        path.insert(path.begin() + best_put_after_index + 1, next_node);
        used[next_node] = true;
    }

    return path;
}

vector<int> greedy_cycle(int start_node, int k, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    int n = d.size();
    vector<char> used(n, false);
    vector<int> cycle;
    cycle.reserve(k);

    cycle.push_back(start_node);
    used[start_node] = true;

    int best_second = -1;
    int best_delta = INT_MAX;

    // add second node to form first edge
    for (int cand = 0; cand < n; cand++)
    {
        if (used[cand])
            continue;
        int delta = d[start_node][cand] + nodes[cand].cost;
        if (delta < best_delta)
        {
            best_delta = delta;
            best_second = cand;
        }
    }

    cycle.push_back(best_second);
    used[best_second] = true;

    while ((int)cycle.size() < k)
    {
        int best_put_after_index = 0;
        int next_node = -1;
        int best_nn = INT_MAX;
        int c_size = (int)cycle.size();
        for (int i = 0; i < c_size; i++)
        {
            int best_next_node_locally = -1;
            int bnnl_min = INT_MAX;
            int put_after = cycle[i];
            int put_before = cycle[(i + 1) % c_size];

            for (int cand = 0; cand < n; cand++)
            {
                if (used[cand])
                    continue;
                int val = d[put_after][cand] + nodes[cand].cost + d[cand][put_before];
                if (c_size > 2)
                {
                    val -= d[put_after][put_before];
                }

                if (val < bnnl_min)
                {
                    bnnl_min = val;
                    best_next_node_locally = cand;
                }
            }

            if (bnnl_min < best_nn)
            {
                best_nn = bnnl_min;
                next_node = best_next_node_locally;
                best_put_after_index = i;
            }
        }

        cycle.insert(cycle.begin() + best_put_after_index + 1, next_node);
        used[next_node] = true;
    }

    return cycle;
}

vector<int> nn_anypos_regret(int start_node, int k, const vector<vector<int>> &d, const vector<Node> &nodes, double w1, double w2)
{
    struct RegretRankingEntry
    {
        int node;
        int first_pos;
        int first_val;
        int second_pos;
        int second_val;
    };

    int n = d.size();
    vector<char> used(n, false);
    vector<int> path;
    path.reserve(k);

    path.push_back(start_node);
    used[start_node] = true;

    while ((int)path.size() < k)
    {

        vector<RegretRankingEntry> ranking;

        for (int i = 0; i < n; i++)
        {
            if (used[i])
                continue;

            int best_first_pos = 0;
            int best_first_val = d[i][path[0]] + nodes[i].cost;
            int best_second_pos = 0;
            int best_second_val = INT_MAX;

            int c_size = (int)path.size();
            for (int pos = 1; pos < c_size; pos++)
            {
                int val = d[path[pos - 1]][i] + d[path[pos]][i] - d[path[pos - 1]][path[pos]] + nodes[i].cost;

                if (val < best_first_val)
                {
                    best_second_val = best_first_val;
                    best_second_pos = best_first_pos;
                    best_first_val = val;
                    best_first_pos = pos;
                }
                else if (val < best_second_val)
                {
                    best_second_val = val;
                    best_second_pos = pos;
                }
            }

            int end_val = d[path[c_size - 1]][i] + nodes[i].cost;
            if (end_val < best_first_val)
            {
                best_second_val = best_first_val;
                best_second_pos = best_first_pos;
                best_first_val = end_val;
                best_first_pos = c_size;
            }
            else if (end_val < best_second_val)
            {
                best_second_val = end_val;
                best_second_pos = c_size;
            }

            ranking.push_back({i, best_first_pos, best_first_val, best_second_pos, best_second_val});
        }

        double best_score = -__DBL_MAX__;
        int best_node = 0;
        int best_pos = 0;

        for (RegretRankingEntry entry : ranking)
        {
            double score = w1 * (double)(entry.second_val - entry.first_val) - w2 * (double)entry.first_val;

            if (score > best_score)
            {
                best_score = score;
                best_node = entry.node;
                best_pos = entry.first_pos;
            }
        }

        path.insert(path.begin() + best_pos, best_node);
        used[best_node] = true;
    }

    return path;
}

vector<int> greedy_cycle_regret(int start_node, int k, const vector<vector<int>> &d, const vector<Node> &nodes, double w1, double w2)
{
    struct RegretRankingEntry
    {
        int node;
        int first_pos;
        int first_val;
        int second_pos;
        int second_val;
    };

    int n = d.size();
    vector<char> used(n, false);
    vector<int> cycle;
    cycle.reserve(k);

    cycle.push_back(start_node);
    used[start_node] = true;

    int best_second = -1;
    int best_delta = INT_MAX;

    // add second node to form first edge
    for (int cand = 0; cand < n; cand++)
    {
        if (used[cand])
            continue;
        int delta = d[start_node][cand] + nodes[cand].cost;
        if (delta < best_delta)
        {
            best_delta = delta;
            best_second = cand;
        }
    }

    cycle.push_back(best_second);
    used[best_second] = true;

    while ((int)cycle.size() < k)
    {

        vector<RegretRankingEntry> ranking;

        for (int i = 0; i < n; i++)
        {
            if (used[i])
                continue;

            int best_first_pos = 0;
            int best_first_val = INT_MAX;
            int best_second_pos = 0;
            int best_second_val = INT_MAX;

            int c_size = (int)cycle.size();
            for (int pos = 1; pos <= c_size; pos++)
            {
                int val = d[cycle[pos - 1]][i] + d[cycle[pos % c_size]][i] + nodes[i].cost;
                if (c_size > 2)
                {
                    val -= d[cycle[pos - 1]][cycle[pos % c_size]];
                }

                if (val < best_first_val)
                {
                    best_second_val = best_first_val;
                    best_second_pos = best_first_pos;
                    best_first_val = val;
                    best_first_pos = pos;
                }
                else if (val < best_second_val)
                {
                    best_second_val = val;
                    best_second_pos = pos;
                }
            }

            ranking.push_back({i, best_first_pos, best_first_val, best_second_pos, best_second_val});
        }

        double best_score = -__DBL_MAX__;
        int best_node = 0;
        int best_pos = 0;

        for (RegretRankingEntry entry : ranking)
        {
            double score = w1 * (double)(entry.second_val - entry.first_val) - w2 * (double)entry.first_val;

            if (score > best_score)
            {
                best_score = score;
                best_node = entry.node;
                best_pos = entry.first_pos;
            }
        }

        cycle.insert(cycle.begin() + best_pos, best_node);
        used[best_node] = true;
    }

    return cycle;
}

// ------------------------------------ HELPERS ------------------------------------ //

void export_tour_svg(const string &filename, const vector<int> &tour, const vector<Node> &nodes)
{
    if (tour.empty())
    {
        cerr << "Warning: Cannot export empty tour.\n";
        return;
    }

    // 1. Determine bounding box for scaling
    int min_x = nodes[0].x, max_x = nodes[0].x;
    int min_y = nodes[0].y, max_y = nodes[0].y;
    int min_cost = nodes[0].cost, max_cost = nodes[0].cost;

    for (const auto &node : nodes)
    {
        min_x = min(min_x, node.x);
        max_x = max(max_x, node.x);
        min_y = min(min_y, node.y);
        max_y = max(max_y, node.y);
        min_cost = min(min_cost, node.cost);
        max_cost = max(max_cost, node.cost);
    }

    // 2. Define SVG canvas parameters
    const int SVG_WIDTH = 1920;
    const int SVG_HEIGHT = 1080;
    const int PADDING = 40; // Space from the edge

    double scale_x = (double)(SVG_WIDTH - 2 * PADDING) / (max_x - min_x + 1);
    double scale_y = (double)(SVG_HEIGHT - 2 * PADDING) / (max_y - min_y + 1);
    double scale = min(scale_x, scale_y); // Use the smaller scale factor to maintain aspect ratio

    // Function to scale coordinates
    auto scale_coord_x = [&](int x)
    {
        return PADDING + (x - min_x) * scale;
    };
    auto scale_coord_y = [&](int y)
    {
        // SVG y-axis is top-down, so we invert the scaling
        return SVG_HEIGHT - PADDING - (y - min_y) * scale;
    };

    // Function to scale cost to radius (min radius 3, max radius 15)
    auto scale_cost_to_radius = [&](int cost)
    {
        if (max_cost == min_cost)
            return 6.0;
        double normalized = (double)(cost - min_cost) / (max_cost - min_cost);
        return 3.0 + normalized * 12.0; // Radius between 3 and 15
    };

    // 3. Open file and write SVG header
    ofstream out(filename);
    if (!out)
    {
        cerr << "Error: cannot create SVG file " << filename << "\n";
        return;
    }

    out << "<svg width=\"" << SVG_WIDTH << "\" height=\"" << SVG_HEIGHT << "\" xmlns=\"http://www.w3.org/2000/svg\">\n";
    // Background color
    out << "  <rect width=\"100%\" height=\"100%\" fill=\"#f8f8f8\"/>\n";
    // Text label for the best objective value
    auto d_matrix = compute_distance_matrix(nodes); // Recompute or pass d
    int obj = tour_objective(tour, d_matrix, nodes);
    out << "  <text x=\"" << PADDING << "\" y=\"" << PADDING / 2.0 << "\" font-family=\"sans-serif\" font-size=\"14\" fill=\"#333\">\n";
    out << "    Best Objective: " << obj << " | Tour Size: " << tour.size() << "\n";
    out << "  </text>\n";

    // 4. Draw edges (lines)
    out << "  \n";
    int m = tour.size();
    for (int i = 0; i < m; ++i)
    {
        int idx1 = tour[i];
        int idx2 = tour[(i + 1) % m];

        double x1 = scale_coord_x(nodes[idx1].x);
        double y1 = scale_coord_y(nodes[idx1].y);
        double x2 = scale_coord_x(nodes[idx2].x);
        double y2 = scale_coord_y(nodes[idx2].y);

        out << "  <line x1=\"" << x1 << "\" y1=\"" << y1 << "\" x2=\"" << x2 << "\" y2=\"" << y2 << "\"\n";
        out << "        stroke=\"#0000FF\" stroke-width=\"2\" stroke-dasharray=\"4,2\"/>\n";
    }

    // 5. Draw nodes (circles)
    out << "  \n";
    int start_node_idx = tour[0]; // Get the index of the first node in the tour

    for (size_t i = 0; i < nodes.size(); ++i)
    {
        int current_x = nodes[i].x;
        int current_y = nodes[i].y;
        int current_cost = nodes[i].cost;

        double cx = scale_coord_x(current_x);
        double cy = scale_coord_y(current_y);
        double r = scale_cost_to_radius(current_cost);

        // Check if the node is in the tour
        bool in_tour = (find(tour.begin(), tour.end(), i) != tour.end());

        string fill_color;
        string stroke_color;
        double stroke_width = 1.5; // Default stroke width

        if (i == start_node_idx)
        {                             // This is the starting node
            fill_color = "#00AA00";   // Green color
            stroke_color = "#006400"; // Darker green border
            stroke_width = 3.0;       // Thicker border for start node
        }
        else if (in_tour)
        {                             // Other selected nodes
            fill_color = "#FF0000";   // Red color
            stroke_color = "#8B0000"; // Darker red border
        }
        else
        {                             // Unselected nodes
            fill_color = "#AAAAAA";   // Grey color
            stroke_color = "#666666"; // Darker grey border
        }

        out << "  <circle cx=\"" << cx << "\" cy=\"" << cy << "\" r=\"" << r << "\"\n";
        out << "          fill=\"" << fill_color << "\" stroke=\"" << stroke_color << "\" stroke-width=\"" << stroke_width << "\">\n";
        out << "    <title>Node " << i << " (x:" << current_x << ", y:" << current_y << ", cost:" << current_cost << (i == start_node_idx ? ", START" : "") << ")</title>\n";
        out << "  </circle>\n";
    }

    // 6. Close SVG tag
    out << "</svg>\n";
    out.close();

    // cout << "SVG visualization saved to: " << filename << "\n";
}

void print_stats(const string &heuristic_name, const vector<int> &objectives, double total_time_ms)
{
    if (objectives.empty())
    {
        cerr << "Error: No objectives recorded for " << heuristic_name << ".\n";
        return;
    }

    int min_obj = *min_element(objectives.begin(), objectives.end());
    int max_obj = *max_element(objectives.begin(), objectives.end());

    long double sum_obj = accumulate(objectives.begin(), objectives.end(), (long double)0.0);
    long double avg_obj = sum_obj / objectives.size();
    
    // Time statistics
    long double avg_time_ms = total_time_ms / objectives.size();

    cout << "\n=========================================================\n";
    cout << " " << heuristic_name << " Stats\n";
    cout << "=========================================================\n";
    cout << "  Min Objective: " << min_obj << "\n";
    cout << "  Max Objective: " << max_obj << "\n";
    cout << "  Avg Objective: " << avg_obj << "\n";
    cout << avg_obj << " (" << min_obj << " - " << max_obj << ")\n";
    cout << "------------------------------------------\n";
    cout << "  Total Running Time: " << total_time_ms / 1000.0 << " s\n";
    cout << "  Avg Time per Run: " << avg_time_ms << " ms\n";
    cout << "=========================================================\n";
}

void export_tour_txt(const string &filename, const vector<int> &tour)
{
    ofstream outfile(filename);
    if (outfile.is_open())
    {
        for (size_t i = 0; i < tour.size(); ++i)
        {
            outfile << tour[i];
            if (i < tour.size() - 1)
            {
                outfile << ", ";
            }
        }
        outfile << "\n";
        outfile.close();
        // cout << "  > Exported best tour indices to " << filename << " (TXT file).\n";
    }
    else
    {
        cerr << "  > ERROR: Unable to open file " << filename << " for writing.\n";
    }
}

// ------------------------------------ ASSIGNMENT 3 LOCAL SEARCH ------------------------------------ //

// --- Delta Calculation Functions ---

// Inter-route: Swap selected node v_idx with unselected node e_idx
int delta_V_E_exchange(const vector<int> &tour, int v_idx, int e_idx, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    int m = tour.size();
    int v = tour[v_idx]; // The node to remove

    int prev_v_idx = (v_idx + m - 1) % m;
    int next_v_idx = (v_idx + 1) % m;
    int prev_v = tour[prev_v_idx];
    int next_v = tour[next_v_idx];

    int dist_delta = (d[prev_v][e_idx] + d[e_idx][next_v]) - (d[prev_v][v] + d[v][next_v]);

    int cost_delta = nodes[e_idx].cost - nodes[v].cost;

    return dist_delta + cost_delta;
}

// Intra-route: Swap two selected nodes v_i and v_j
int delta_swap(const vector<int> &tour, int i, int j, const vector<vector<int>> &d)
    {
        if (i == j) return 0;
        int m = tour.size();

        if (i > j) swap(i, j);

        int v_i = tour[i];
        int v_j = tour[j];

        int dist_delta = 0;

        if (abs(i - j) == 1) // adjacent nodes
        {
            int prev = (i - 1 + m) % m;
            int next = (j + 1) % m;
            dist_delta = (d[tour[prev]][v_j]  + d[v_i][tour[next]])
                        - (d[tour[prev]][v_i] + d[v_j][tour[next]]);
        }
        else if ((i == 0 && j == m - 1))
        {
            int prev = (j - 1 + m) % m;
            int next = (i + 1) % m;
            dist_delta = (d[tour[prev]][v_i]  + d[v_j][tour[next]])
                        - (d[tour[prev]][v_j] + d[v_i][tour[next]]);
        }
        else // non-adjacent nodes
        {
            int prev_i = tour[(i + m - 1) % m];
            int next_i = tour[(i + 1) % m];

            int prev_j = tour[(j + m - 1) % m];
            int next_j = tour[(j + 1) % m];

            dist_delta = (d[prev_i][v_j] + d[v_j][next_i] + d[prev_j][v_i] + d[v_i][next_j]) - 
                        (d[prev_i][v_i] + d[v_i][next_i] + d[prev_j][v_j] + d[v_j][next_j]);
        }

        return dist_delta;
    }

// Intra-route: 2-opt, exchange edges (i, i+1) and (j, j+1)
int delta_2opt(const vector<int> &tour, int i, int j, const vector<vector<int>> &d)
{
    int m = tour.size();
    
    int i_plus_1 = (i + 1) % m;
    int j_plus_1 = (j + 1) % m;

    if (i == j || i_plus_1 == j || j_plus_1 == i) return INT_MAX;
    
    // Edges (i, i+1) and (j, j+1) are replaced by (i, j) and (i+1, j+1)
    int v_i = tour[i];
    int v_i_plus_1 = tour[i_plus_1];
    int v_j = tour[j];
    int v_j_plus_1 = tour[j_plus_1];
    
    int dist_delta = (d[v_i][v_j] + d[v_i_plus_1][v_j_plus_1]) - (d[v_i][v_i_plus_1] + d[v_j][v_j_plus_1]);

    return dist_delta;
}

// --- Apply Move Functions ---

void apply_V_E_exchange(vector<int> &tour, int v_idx, int e_idx)
{
    tour[v_idx] = e_idx;
}

void apply_swap(vector<int> &tour, int i, int j)
{
    swap(tour[i], tour[j]);
}

void apply_2opt(vector<int> &tour, int i, int j)
{
    int m = tour.size();
    int i_plus_1 = (i + 1) % m;

    if (i_plus_1 == 0 && j == m - 1) return; // No change if full reversal

    if (i_plus_1 <= j) // Simple case: reverse segment between i+1 and j
    {
        reverse(tour.begin() + i_plus_1, tour.begin() + j + 1);
    }
    else
    {
        vector<int> segment;
        for (int k = i_plus_1; k < m; ++k) segment.push_back(tour[k]);
        for (int k = 0; k <= j; ++k) segment.push_back(tour[k]);
        
        reverse(segment.begin(), segment.end());

        // Re-insert reversed segment
        int current = 0;
        for (int k = i_plus_1; k < m; ++k) tour[k] = segment[current++];
        for (int k = 0; k <= j; ++k) tour[k] = segment[current++];
    }
}

// --- Local Search Functions ---

// Local Search steepest
vector<int> local_search_steepest(vector<int> tour, const vector<vector<int>> &d, const vector<Node> &nodes, bool use_swap_intra)
{
    int n = d.size();
    int k = tour.size();
    
    mt19937 rng{random_device{}()};

    vector<bool> is_selected(n, false);
    for(int v : tour) is_selected[v] = true;
    
    while (true)
    {
        Move best_move;
        best_move.delta = 0;
        
        // 1. Inter-route: V-E Exchange
        for (int i = 0; i < k; ++i)
        {
            for (int j = 0; j < n; ++j) 
            {
                if (is_selected[j]) continue;
                
                int delta = delta_V_E_exchange(tour, i, j, d, nodes);
                
                if (delta < best_move.delta)
                {
                    best_move.delta = delta;
                    best_move.type = 0; // V-E
                    best_move.i = i; 
                    best_move.j = j; 
                }
            }
        }
 
        // 2. Intra-route: Swap OR 2-opt
        for (int i = 0; i < k; ++i)
        {
            for (int j = i + 1; j < k; ++j)
            {
                int delta = INT_MAX;
                int move_type = -1;

                if (use_swap_intra)
                {
                    delta = delta_swap(tour, i, j, d);
                    move_type = 1; // Swap
                }
                else
                {
                    delta = delta_2opt(tour, i, j, d);
                    move_type = 2; // 2-opt
                }
                
                if (delta < best_move.delta)
                {
                    best_move.delta = delta;
                    best_move.type = move_type;
                    best_move.i = i;
                    best_move.j = j;
                }
            }
        }

        if (best_move.delta >= 0)
        {
            break;
        }

        if (best_move.type == 0)
        {
            int removed_node = tour[best_move.i];
            apply_V_E_exchange(tour, best_move.i, best_move.j);
            is_selected[removed_node] = false;
            is_selected[best_move.j] = true;
        }
        else if (best_move.type == 1)
        {
            apply_swap(tour, best_move.i, best_move.j);
        }
        else if (best_move.type == 2)
        {
            apply_2opt(tour, best_move.i, best_move.j);
        }
        // cout << "applied move type " << best_move.type << " with delta " << best_move.delta << " moves: " << best_move.i << ", " << best_move.j << "\n";
    }
    return tour;
}

// Local Search greedy
vector<int> local_search_greedy(vector<int> tour, const vector<vector<int>> &d, const vector<Node> &nodes, bool use_swap_intra)
{
    int n = d.size();
    int k = tour.size();

    mt19937 rng(random_device{}());

    vector<bool> is_selected(n, false);
    for(int v : tour) is_selected[v] = true;

    while (true)
    {
        bool improved_in_iteration = false;

        // Setup indices for random iteration over tour nodes
        vector<int> tour_indices(k);
        iota(tour_indices.begin(), tour_indices.end(), 0);

        vector<int> unselected_nodes;
        for (int i = 0; i < n; ++i)
        {
            if (!is_selected[i])
                unselected_nodes.push_back(i);
        }

        // Random order of neighborhood types (0: Inter, 1: Intra)
        vector<int> neighborhood_order = {0, 1};
        shuffle(neighborhood_order.begin(), neighborhood_order.end(), rng);

        for (int move_type_code : neighborhood_order)
        {
            if (move_type_code == 0)
            {
                shuffle(tour_indices.begin(), tour_indices.end(), rng); // Random order for selected node
                shuffle(unselected_nodes.begin(), unselected_nodes.end(), rng); // Random order for unselected node

                for (int i : tour_indices)
                {
                    for (int u : unselected_nodes)
                    {
                        int delta = delta_V_E_exchange(tour, i, u, d, nodes);

                        if (delta < 0)
                        {
                            // Found the first improving move (Greedy Acceptance)
                            int removed_node = tour[i];
                            apply_V_E_exchange(tour, i, u); 
                            
                            is_selected[removed_node] = false;
                            is_selected[u] = true;
                            
                            improved_in_iteration = true;
                            goto next_iteration; 
                        }
                    }
                }
            }
            else 
            {
                shuffle(tour_indices.begin(), tour_indices.end(), rng); // Random order for 'i'

                for (int i : tour_indices)
                {
                    vector<int> j_indices;
                    for (int l = i + 1; l < k; ++l)
                        j_indices.push_back(l);
                    shuffle(j_indices.begin(), j_indices.end(), rng);

                    for (int j : j_indices)
                    {
                        int delta = INT_MAX;
                        int applied_type = -1;

                        if (use_swap_intra)
                        {
                            delta = delta_swap(tour, i, j, d);
                            applied_type = 1; // Swap
                        }
                        else
                        {
                            delta = delta_2opt(tour, i, j, d);
                            applied_type = 2; // 2-opt
                        }

                        if (delta < 0)
                        {
                            // Found the first improving move (Greedy Acceptance)
                            if (applied_type == 1)
                            {
                                apply_swap(tour, i, j);
                            }
                            else if (applied_type == 2)
                            {
                                apply_2opt(tour, i, j);
                            }

                            improved_in_iteration = true;
                            goto next_iteration; // Found improvement, break inner loops and restart main loop
                        }
                    }
                }
                
            }
        }

    next_iteration:; // Label for breaking out of nested loops

        // Check the stopping condition
        if (!improved_in_iteration)
        {
            // No improving move was found in the complete iteration over all neighborhoods
            break; 
        }
    }
    return tour;
}

// ------------------------------------ CANDIDATE LISTS ------------------------------------ //

const int L_CANDIDATES = 10;

vector<vector<int>> compute_candidate_edges(int n, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    vector<vector<int>> candidate_list(n);

    for (int i = 0; i < n; i++)
    {
        vector<pair<int, int>> nearest;
        for (int j = 0; j < n; j++)
        {
            if (i == j) continue;
            int cost_metric = d[i][j] + nodes[j].cost;
            nearest.push_back({cost_metric, j});
        }

        sort(nearest.begin(), nearest.end());

        for (int l = 0; l < min((int)nearest.size(), L_CANDIDATES); l++)
        {
            candidate_list[i].push_back(nearest[l].second);
        }
    }
    return candidate_list;
}

// Local Search steepest Candidate
vector<int> local_search_steepest_candidate(vector<int> tour, const vector<vector<int>> &d, const vector<Node> &nodes, const vector<vector<int>> &candidate_list)
{
    int n = d.size();
    int k = tour.size();

    vector<bool> is_selected(n, false);
    for(int v : tour) is_selected[v] = true;

    while (true)
    {
        Move best_move;
        best_move.delta = 0;

        for(int i = 0; i < k; i++) {
            int current_node = tour[i];

            for(int candidate: candidate_list[current_node]) {
                if (tour[(i + 1) % k] == candidate || tour[(i + k - 1) % k] == candidate){
                    continue;
                } else if(is_selected[candidate]) {
                    auto it = find(tour.begin(), tour.end(), candidate);
                    int j = distance(tour.begin(), it);

                    int delta1 = delta_2opt(tour, i, j, d);

                    int i2 = (i + k - 1) % k;
                    int j2 = (j + k - 1) % k;
                    int delta2 = delta_2opt(tour, i2, j2, d);

                    if (delta1 < best_move.delta)
                    {
                        best_move.delta = delta1;
                        best_move.type = 2; // 2-opt
                        best_move.i = i;
                        best_move.j = j;
                    }

                    if (delta2 < best_move.delta)
                    {
                        best_move.delta = delta2;
                        best_move.type = 2; // 2-opt
                        best_move.i = i2;
                        best_move.j = j2;
                    }
                    
                } else if (!is_selected[candidate]) {
                    int delta1 = delta_V_E_exchange(tour, (i + k - 1) % k, candidate, d, nodes);
                    int delta2 = delta_V_E_exchange(tour, (i + 1) % k, candidate, d, nodes);
                    if (delta1 < best_move.delta)
                    {
                        best_move.delta = delta1;
                        best_move.type = 0; 
                        best_move.i = (i + k - 1) % k;
                        best_move.j = candidate;
                    }

                    if (delta2 < best_move.delta)
                    {
                        best_move.delta = delta2;
                        best_move.type = 0; 
                        best_move.i = (i + 1) % k;
                        best_move.j = candidate;
                    }
                }
                
                
            }
        }

        if (best_move.delta >= 0)
        {
            break;
        }

        if (best_move.type == 0)
        {
            int removed_node = tour[best_move.i];
            apply_V_E_exchange(tour, best_move.i, best_move.j);
            is_selected[removed_node] = false;
            is_selected[best_move.j] = true;
        }
        else if (best_move.type == 2)
        {
            apply_2opt(tour, best_move.i, best_move.j);
        }
    }
    return tour;
}

// --- Experiment Helper functions ---
vector<int> get_greedy_start(int start_node, int k, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    return nn_anypos_regret(start_node, k, d, nodes, 0.5, 0.5);
}

// ------------------------------------ ASSIGNMENT 5: LIST OF MOVES (LM) ------------------------------------ //
struct MoveLM {
    int delta;
    int type; // 0: V-E, 2: 2-opt
    
    // Nodes defining the move.
    // type 0: n1=prev, n2=v_to_remove, n3=next, n4=e_to_add
    // type 2: n1=v_i, n2=v_i+1, n3=v_j, n4=v_j+1
    int n1, n2, n3, n4;

    // For sorting (steepest first)
    bool operator<(const MoveLM& other) const {
        return delta < other.delta;
    }

    bool operator>(const MoveLM& other) const {
        return delta > other.delta;
    }
};

void update_pos_after_2opt(vector<int>& tour, int i, int j, vector<int>& node_pos)
{
    int m = tour.size();
    int i_plus_1 = (i + 1) % m;

    // CASE 1 — simple non-wrap segment
    if (i_plus_1 <= j)
    {
        // reversed segment is tour[i+1 ... j]
        for (int t = i_plus_1; t <= j; ++t) {
            node_pos[tour[t]] = t;
        }
        return;
    }

    // CASE 2 — wrap-around segment: reversed region is
    // tour[i+1 ... m-1] followed by tour[0 ... j]

    // First: update [i+1 ... m-1]
    for (int t = i_plus_1; t < m; ++t) {
        node_pos[tour[t]] = t;
    }

    // Then: update [0 ... j]
    for (int t = 0; t <= j; ++t) {
        node_pos[tour[t]] = t;
    }
}

void update_LM(const vector<int>& tour, const vector<vector<int>>& d, const vector<Node>& nodes, 
               const vector<bool>& is_selected, priority_queue<MoveLM, vector<MoveLM>, greater<MoveLM>>& LM, int n2, const vector<int>& node_pos) 
{
    int k = tour.size();
    int n = d.size();

    
    if (is_selected[n2])
    {
        // 1. V-E
        int i = node_pos[n2];
        int n1 = tour[(i + k - 1) % k]; // prev
        int n3 = tour[(i + 1) % k]; // next
        
        for (int n4 = 0; n4 < n; ++n4) { // e_to_add
            if (is_selected[n4]) continue;
            
            int dist_delta = (d[n1][n4] + d[n4][n3]) - (d[n1][n2] + d[n2][n3]);
            int cost_delta = nodes[n4].cost - nodes[n2].cost;
            int delta = dist_delta + cost_delta;
            
            if (delta < 0) {
                LM.push({delta, 0, n1, n2, n3, n4});
            }
        }

        // 2. 2-Opt
        for (int j = i + 1; j < k; ++j) {
            
            int delta = delta_2opt(tour, i, j, d);
            
            if (delta < 0) {
                int i_plus_1 = (i + 1) % k;
                int j_plus_1 = (j + 1) % k;
                int n1 = tour[i];
                int n2 = tour[i_plus_1];
                int n3 = tour[j];
                int n4 = tour[j_plus_1];
                LM.push({delta, 2, n1, n2, n3, n4});
            }
        }
    }      
}

vector<int> local_search_steepest_LM(vector<int> tour, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    int n = d.size();
    int k = tour.size();
    vector<bool> is_selected(n, false);
    for(int v : tour) is_selected[v] = true;
    vector<int> node_pos(n, -1);
    for (int i = 0; i < k; i++) node_pos[tour[i]] = i;
    
    priority_queue<MoveLM, vector<MoveLM>, greater<MoveLM>> LM;
    vector<MoveLM> temp_invalid_moves;

    unordered_set<int> affected_nodes(tour.begin(), tour.end());

    while (true) 
    {
        for(int node: affected_nodes) {
            update_LM(tour, d, nodes, is_selected, LM, node, node_pos);
        }
        affected_nodes.clear();

        for(MoveLM m: temp_invalid_moves) {
            LM.push(m);
        }
        temp_invalid_moves.clear();
        bool applied_move_this_iteration = false;

        // Iterate through sorted list of moves
        while(!LM.empty())
        {
            MoveLM m = LM.top();
            LM.pop();
            
            bool permanently_invalid = false;
            bool applicable = false;
            
            // --- Store details for potential application ---
            int apply_case = 0; // 1: V-E, 2: 2-opt-fwd, 3: 2-opt-rev
            int ve_idx = -1;
            int i_idx = -1, j_idx = -1;

            // --- Validate Move ---
            if (m.type == 0) // V-E Move
            {
                // Rule C: node-to-unselect is no longer in tour
                if (!is_selected[m.n2]) {
                    permanently_invalid = true;
                } // Logical Rule: node-to-add is already in tour
                else if (is_selected[m.n4]) {
                    permanently_invalid = true;
                }
                else {
                    // Check if neighbors are the same
                    // Find node to remove
                    int idx = node_pos[m.n2];
                    if (tour[(idx + k - 1) % k] == m.n1 && tour[(idx + 1) % k] == m.n3) {
                        applicable = true;
                        apply_case = 1;
                        ve_idx = idx;
                    } else {
                        temp_invalid_moves.push_back(m);
                    }
                    // else: neighbors changed, temporarily invalid
                }
            }
            else if (m.type == 2) // 2-Opt Move
            {
                // Rule: One of the nodes isn't even in the tour
                if (!is_selected[m.n1] || !is_selected[m.n2] || 
                    !is_selected[m.n3] || !is_selected[m.n4]) {
                    permanently_invalid = true;
                }
                else {
                    int idx = node_pos[m.n1];

                    int jdx = node_pos[m.n3];

                    // Case 1: Same relative direction (fwd/fwd)
                    if (tour[(idx + 1) % k] == m.n2 && tour[(jdx + 1) % k] == m.n4) {
                        applicable = true;
                        apply_case = 2;
                        i_idx = idx;
                        j_idx = jdx;
                    }
                    // Case 2: Both reversed (rev/rev)
                    else if (tour[(idx + k - 1) % k] == m.n2 && tour[(jdx + k - 1) % k] == m.n4) {
                        applicable = true;
                        apply_case = 3;
                        i_idx = (idx + k - 1) % k; // Apply to i-1, j-1
                        j_idx = (jdx + k - 1) % k;
                    }
                    // Rule B: Check if edge (n1,n2) or (n2,n1) is broken
                    else if (tour[(idx + 1) % k] != m.n2 && tour[(idx + k - 1) % k] != m.n2) {
                        permanently_invalid = true;
                    }
                    // Rule B: Check if edge (n3,n4) or (n4,n3) is broken
                    else if (tour[(jdx + 1) % k] != m.n4 && tour[(jdx + k - 1) % k] != m.n4) {
                        permanently_invalid = true;
                    } else {
                        temp_invalid_moves.push_back(m);
                    }
                    // else: temporarily invalid (e.g., mixed directions), leave in LM
                }
            }

            // --- Take Action ---
            if (applicable) {
                // Apply the move
                if (apply_case == 1) {
                    apply_V_E_exchange(tour, ve_idx, m.n4);
                    is_selected[m.n2] = false;
                    is_selected[m.n4] = true;
                    node_pos[m.n4] = node_pos[m.n2];
                    node_pos[m.n2] = -1;
                } else if (apply_case == 2 || apply_case == 3) {
                    apply_2opt(tour, i_idx, j_idx);
                    update_pos_after_2opt(tour, i_idx, j_idx, node_pos);
                }

                affected_nodes.insert(m.n1);
                affected_nodes.insert(m.n2);
                affected_nodes.insert(m.n3);
                affected_nodes.insert(m.n4);
               
                applied_move_this_iteration = true;
            }
            // else: temporarily invalid, "go to the next move"
        }

        // --- Check Iteration Outcome ---
        if (!applied_move_this_iteration) {
            // We went through the whole LM and applied nothing.
            // This means all remaining moves are temporarily invalid.
            // We have reached a local optimum.
            break; // Exit while(true) loop
        }

        // remove invalid or applied moves from LM
    }
    return tour;
}


// ------------------------------------ ASSIGNMENT 6: MSLS, ILS ------------------------------------ //

double msls(const vector<vector<int>> &d, const vector<Node> &nodes) {
    const int ITERATIONS = 200;      // number of local-search runs inside one MSLS run
    const int N_EXPERIMENTS = 20;    // number of independent MSLS runs (to collect statistics)
    
    int n = d.size();
    int k = (n + 1) / 2; // keep same k as main

    vector<int> msls_best_objectives; // best objective of each MSLS run
    msls_best_objectives.reserve(N_EXPERIMENTS);

    int global_best_obj = INT_MAX;
    vector<int> global_best_tour;

    mt19937 rng{random_device{}()};

    auto total_start = chrono::high_resolution_clock::now();

    for (int exp = 0; exp < N_EXPERIMENTS; ++exp)
    {
        int best_obj_this_msls = INT_MAX;
        vector<int> best_tour_this_msls;

        for (int it = 0; it < ITERATIONS; ++it)
        {
            // start from a random solution of size k
            vector<int> start_tour = random_solution(n, k);

            // apply steepest local search (use 2-opt intra-route)
            vector<int> final_tour = local_search_steepest(start_tour, d, nodes, false);

            int obj = tour_objective(final_tour, d, nodes);

            if (obj < best_obj_this_msls)
            {
                best_obj_this_msls = obj;
                best_tour_this_msls = final_tour;
            }
        }

        // record best objective from this MSLS run
        msls_best_objectives.push_back(best_obj_this_msls);

        // update global best across all MSLS runs
        if (best_obj_this_msls < global_best_obj)
        {
            global_best_obj = best_obj_this_msls;
            global_best_tour = best_tour_this_msls;
        }

        cout << "MSLS run " << (exp + 1) << "/" << N_EXPERIMENTS << " finished. Best obj this run: " << best_obj_this_msls << "\n";
    }

    auto total_end = chrono::high_resolution_clock::now();
    auto total_duration = chrono::duration_cast<chrono::milliseconds>(total_end - total_start);
    double total_time_ms = total_duration.count();

    // Print aggregated statistics
    print_stats("MSLS (Steepest, 2-opt, Random_INIT)", msls_best_objectives, total_time_ms);

    export_tour_svg("best_msls_steepest_2opt_tour.svg", global_best_tour, nodes);
    export_tour_txt("best_msls_steepest_2opt_tour.txt", global_best_tour);
    cout << "Exported global best MSLS tour (obj=" << global_best_obj << ").\n";

    return total_time_ms / N_EXPERIMENTS;
}

// ---------------------------------------------------------------------------
// ITERATED LOCAL SEARCH (ILS)
// perturbation = swap X random nodes in the tour
// X = 20 random nodes  => 10 swaps
// ---------------------------------------------------------------------------

vector<int> perturb(const vector<int>& tour, int X = 20)
{
    mt19937 rng{random_device{}()};
    vector<int> new_tour = tour;
    int m = tour.size();

    int num_swaps = X / 2;  // each swap affects 2 nodes

    uniform_int_distribution<int> dist(0, m - 1);

    for (int s = 0; s < num_swaps; s++)
    {
        int i = dist(rng);
        int j = dist(rng);
        if (i == j) continue;
        swap(new_tour[i], new_tour[j]);
    }
    return new_tour;
}


// ---------------------------------------------------------------------------
// ILS main procedure
// Runs until time > time_limit_ms
// Returns: best solution found, writes statistics, counts LS runs
// ---------------------------------------------------------------------------
struct ILSResultStats {
    int X;
    double avg_score;
    int min_score;
    int max_score;
};


void ils(const vector<vector<int>>& d,
         const vector<Node>& nodes,
         double time_limit_ms,
         int X)
{
    const int N_EXPERIMENTS = 20;

    int n = d.size();
    int k = (n + 1) / 2;

    vector<int> best_overall;
    int best_overall_obj = INT_MAX;

    vector<int> ils_results; 
    vector<int> ls_counts;   // number of local searches per ILS run

    mt19937 rng{random_device{}()};

    auto global_start = chrono::high_resolution_clock::now();

    // ------------------------- run ILS N times -----------------------
    for (int run = 0; run < N_EXPERIMENTS; run++)
    {
        auto start_run = chrono::high_resolution_clock::now();

        // 1. Initial solution
        vector<int> current = random_solution(n, k);
        current = local_search_steepest(current, d, nodes, false);

        int current_obj = tour_objective(current, d, nodes);

        vector<int> best = current;
        int best_obj = current_obj;

        int ls_runs = 1;  // we already ran 1 LS

        // 2. ILS Loop
        while (true)
        {
            auto now = chrono::high_resolution_clock::now();
            double elapsed_ms = chrono::duration_cast<chrono::milliseconds>(now - start_run).count();

            if (elapsed_ms >= time_limit_ms)
                break;

            // --- Perturbation ---
            vector<int> perturbed = perturb(best, X);

            // --- Local search ---
            vector<int> improved = local_search_steepest(perturbed, d, nodes, false);
            ls_runs++;

            int obj = tour_objective(improved, d, nodes);

            // accept if better
            if (obj < best_obj)
            {
                best_obj = obj;
                best = improved;
            }
        }

        // record results
        ils_results.push_back(best_obj);
        ls_counts.push_back(ls_runs);

        if (best_obj < best_overall_obj)
        {
            best_overall_obj = best_obj;
            best_overall = best;
        }

        cout << "ILS run " << run + 1
             << ": best obj=" << best_obj
             << " | LS calls=" << ls_runs << "\n";
    }

    // ------------------------- statistics ------------------------
    auto global_end = chrono::high_resolution_clock::now();
    double total_time_ms = chrono::duration_cast<chrono::milliseconds>(global_end - global_start).count();

    print_stats("ILS (Steepest, 2-opt, perturbed with 20-node swap)", ils_results, total_time_ms);

    // Print LS run counts
    cout << "\nNumber of basic LS runs per ILS execution:\n";
    for (int x : ls_counts) cout << x << " ";
    cout << "\n";

    export_tour_svg("best_ils_steepest_2opt_tour.svg", best_overall, nodes);
    export_tour_txt("best_ils_steepest_2opt_tour.txt", best_overall);
}


struct ILSBatchResult {
    int min_score;
    int max_score;
    double avg_score;
};

ILSBatchResult ils_run_batch(const vector<vector<int>>& d,
                             const vector<Node>& nodes,
                             double time_limit_ms,
                             int X,
                             int R = 20)
{
    vector<int> scores;
    scores.reserve(R);

    mt19937 rng{random_device{}()};

    for (int r = 0; r < R; r++)
    {
        // ---- run ONE ILS instance ----
        vector<int> current = random_solution(nodes.size(), (nodes.size() + 1) / 2);
        current = local_search_steepest(current, d, nodes, false);

        int current_obj = tour_objective(current, d, nodes);

        auto start = chrono::high_resolution_clock::now();

        while (true)
        {
            auto now = chrono::high_resolution_clock::now();
            double elapsed_ms = chrono::duration_cast<chrono::milliseconds>(now - start).count();
            if (elapsed_ms >= time_limit_ms)
                break;

            vector<int> p = perturb(current, X);
            vector<int> improved = local_search_steepest(p, d, nodes, false);
            int obj = tour_objective(improved, d, nodes);

            if (obj < current_obj)
            {
                current = improved;
                current_obj = obj;
            }
        }

        scores.push_back(current_obj);
    }

    ILSBatchResult out;
    out.min_score = *min_element(scores.begin(), scores.end());
    out.max_score = *max_element(scores.begin(), scores.end());
    out.avg_score = accumulate(scores.begin(), scores.end(), 0.0) / scores.size();

    return out;
}

void run_ils_x_experiment(const vector<vector<int>>& d,
                          const vector<Node>& nodes,
                          double time_limit_ms)
{
    vector<int> test_X = {24, 28};
    vector<ILSResultStats> all_stats;

    cout << "\n===== Running ILS Perturbation Strength Experiment =====\n";

    for (int X : test_X)
    {
        cout << "\n--- Testing X = " << X << " ---\n";

        // Run ILS 20 times INTERNALLY
        auto res = ils_run_batch(d, nodes, time_limit_ms, X);

        cout << "min=" << res.min_score
             << ", avg=" << res.avg_score
             << ", max=" << res.max_score << "\n";

        ILSResultStats s;
        s.X = X;
        s.min_score = res.min_score;
        s.max_score = res.max_score;
        s.avg_score = res.avg_score;

        all_stats.push_back(s);
    }

    // Save CSV
    ofstream fout("ils_x_sweep.csv");
    fout << "X,avg,min,max\n";
    for (auto &st : all_stats)
        fout << st.X << "," << st.avg_score << "," << st.min_score << "," << st.max_score << "\n";
    fout.close();

    cout << "\nExperiment complete. Results written to ils_x_sweep.csv\n";
}


// ------------------------------------ ASSIGNMENT 7: LNS ------------------------------------ //
vector<int> destroyLNS(const vector<int>& tour, const vector<vector<int>>& d, const vector<Node>& nodes) {
    int current_k = tour.size();
    int remove_count = (int)(0.30 * current_k); // Remove 30%
    if (remove_count < 1) remove_count = 1;

    static mt19937 rng{random_device{}()};
    uniform_real_distribution<double> noise_dist(0.6, 1.2); 

    // 1. Calculate "Badness" (Cost Contribution) for each node in the tour
    // Contribution = d(prev, node) + d(node, next) + node.cost
    vector<pair<double, int>> node_scores; // {noisy_cost, index_in_tour}
    node_scores.reserve(current_k);

    for (int i = 0; i < current_k; ++i) {
        int prev_node = tour[(i + current_k - 1) % current_k];
        int curr_node = tour[i];
        int next_node = tour[(i + 1) % current_k];

        int valid_cost = d[prev_node][curr_node] + d[curr_node][next_node] + nodes[curr_node].cost;

        double noisy_cost = (double)valid_cost * noise_dist(rng); // randomization

        node_scores.push_back({noisy_cost, i});
    }

    sort(node_scores.rbegin(), node_scores.rend());

    // 3. Identify indices to remove
    unordered_set<int> indices_to_remove;
    for (int i = 0; i < remove_count; ++i) {
        indices_to_remove.insert(node_scores[i].second);
    }

    // 4. Construct the destroyed tour
    vector<int> destroyed;
    destroyed.reserve(current_k - remove_count);
    for (int i = 0; i < current_k; ++i) {
        if (indices_to_remove.find(i) == indices_to_remove.end()) {
            destroyed.push_back(tour[i]);
        }
    }

    return destroyed;
}

vector<int> repairLNS(const vector<int>& broken_tour, const vector<vector<int>>& d, const vector<Node>& nodes) {
    vector<int> tour = broken_tour;
    int n = d.size();
    int k = (n + 1) / 2; // Target size

    // 1. Mark currently used nodes
    vector<bool> used(n, false);
    for (int v : tour) {
        used[v] = true;
    }

    // Regret weights
    double w1 = 0.5;
    double w2 = 0.5;

    // 2. Loop until tour is rebuilt to size k
    while ((int)tour.size() < k) {
        
        int best_node_to_insert = -1;
        int best_insertion_index = -1;
        double max_weighted_regret = -1e18;

        int current_tour_size = tour.size();

        // Evaluate every unused node
        for (int candidate = 0; candidate < n; ++candidate) {
            if (used[candidate]) continue;

            // Find best and second best insertion positions for this candidate
            int best_val = INT_MAX;
            int best_pos = -1;
            int second_best_val = INT_MAX;
            
            // Try inserting candidate between tour[i] and tour[i+1]
            for (int i = 0; i < current_tour_size; ++i) {
                int u = tour[i];
                int v = tour[(i + 1) % current_tour_size];

                // Cost change: add (u, cand), add (cand, v), remove (u, v), add cost(cand)
                int insertion_cost = d[u][candidate] + d[candidate][v] - d[u][v] + nodes[candidate].cost;

                if (insertion_cost < best_val) {
                    second_best_val = best_val;
                    best_val = insertion_cost;
                    best_pos = i;
                } else if (insertion_cost < second_best_val) {
                    second_best_val = insertion_cost;
                }
            }

            if (second_best_val == INT_MAX) second_best_val = best_val;

            // Calculate Regret Score
            // We want to maximize: w1 * (regret) - w2 * (cost)
            // Regret = 2nd_best - 1st_best
            double regret = (double)(second_best_val - best_val);
            double score = w1 * regret - w2 * (double)best_val;

            if (score > max_weighted_regret) {
                max_weighted_regret = score;
                best_node_to_insert = candidate;
                best_insertion_index = best_pos;
            }
        }

        // 3. Insert the winner
        if (best_node_to_insert != -1) {
            // Insert after index at position i + 1
            tour.insert(tour.begin() + best_insertion_index + 1, best_node_to_insert);
            used[best_node_to_insert] = true;
        } else {
            // Should not happen if k < n
            break;
        }
    }

    return tour;
}

vector<int> lns(const vector<vector<int>>& d, const vector<Node>& nodes, double time_limit_ms, bool useLS = false) {
    int n = d.size();
    int k = (n + 1) / 2;
    mt19937 rand_start_rng{6767};
    
    auto start_run = chrono::high_resolution_clock::now();

    // 1. Initial solution
    vector<int> current = random_solution(n, k);
    current = local_search_steepest(current, d, nodes, false);

    int current_obj = tour_objective(current, d, nodes);

    vector<int> best = current;
    int best_obj = current_obj;

    int loop_runs = 1;  // we already ran 1 LS

    // 2. LNS Loop
    while (true) {
        auto now = chrono::high_resolution_clock::now();
        double elapsed_ms = chrono::duration_cast<chrono::milliseconds>(now - start_run).count();

        if (elapsed_ms >= time_limit_ms)
            break;

        // --- Destroy ---
        vector<int> destroyed = destroyLNS(best, d, nodes);

        // --- Repair ---
        vector<int> repaired = repairLNS(destroyed, d, nodes);

        // --- Local search ---
        vector<int> improved;

        if (useLS)
        {
            improved = local_search_steepest(repaired, d, nodes, false);
        } else {
            improved = repaired;
        }
        
        loop_runs++;

        int obj = tour_objective(improved, d, nodes);

        // accept if better
        if (obj < best_obj)
        {
            best_obj = obj;
            best = improved;
        }
    }
    
    cout << "\nNumber of iterations of main loop (LNS): " << loop_runs << endl;

    return best;
}

void run_lns_experiment(const vector<vector<int>> &d, const vector<Node> &nodes, double time_limit_ms, bool useLS = false) {
    const int N_EXPERIMENTS = 20;

    int n = d.size();
    int k = (n + 1) / 2;

    vector<int> best_overall;
    int best_overall_obj = INT_MAX;

    vector<int> lls_results; 

    auto global_start = chrono::high_resolution_clock::now();

    // ------------------------- run LNS N times -----------------------
    for (int run = 0; run < N_EXPERIMENTS; run++)
    {

        vector<int> best = lns(d, nodes, time_limit_ms, useLS);
        int best_obj = tour_objective(best, d, nodes);

        // record results
        lls_results.push_back(best_obj);

        if (best_obj < best_overall_obj)
        {
            best_overall_obj = best_obj;
            best_overall = best;
        }
    }

    // ------------------------- statistics ------------------------
    auto global_end = chrono::high_resolution_clock::now();
    double total_time_ms = chrono::duration_cast<chrono::milliseconds>(global_end - global_start).count();

    if (useLS)
    {
        print_stats("LNS with LS after Destroy-Repair", lls_results, total_time_ms);
        export_tour_svg("LNS_with_LS_tour.svg", best_overall, nodes);
        export_tour_txt("LNS_with_LS_tour.txt", best_overall);
    } else {
        print_stats("LNS without LS after Destroy-Repair", lls_results, total_time_ms);
        export_tour_svg("LNS_without_LS_tour.svg", best_overall, nodes);
        export_tour_txt("LNS_without_LS_tour.txt", best_overall);
    }
}


void run_local_search_experiment(const string& name, bool steepest, bool use_swap, bool random_start, int n, int k, const vector<vector<int>> &d, const vector<Node> &nodes, bool candidate = false, bool candidatelistnottimed = false)
{
    const int N_RUNS = 200;
    vector<int> objectives;
    int best_obj = INT_MAX;
    vector<int> best_tour;

    mt19937 rand_start_rng{6767};

    vector<vector<int>> candidate_list;
    if (candidatelistnottimed)
    {
        candidate_list = compute_candidate_edges(n, d, nodes);
    }

    auto total_start = chrono::high_resolution_clock::now();

    for (int t = 0; t < N_RUNS; t++)
    {
        vector<int> start_tour;
        if (random_start)
        {
            start_tour = random_solution(n, k);

        }
        else
        {
            int start_node = t % n;
            start_tour = get_greedy_start(start_node, k, d, nodes);
        }

        vector<int> final_tour;
        if (steepest)
        {
            final_tour = local_search_steepest(start_tour, d, nodes, use_swap);
        }
        else if (candidate)
        {
            if (!candidatelistnottimed)
            {
                candidate_list = compute_candidate_edges(n, d, nodes);
            }
            final_tour = local_search_steepest_candidate(start_tour, d, nodes, candidate_list);
        }
        else 
        {
            final_tour = local_search_greedy(start_tour, d, nodes, use_swap);
        }

        int obj = tour_objective(final_tour, d, nodes);
        objectives.push_back(obj);

        if (obj < best_obj)
        {
            best_obj = obj;
            best_tour = final_tour;
        }
    }

    auto total_end = chrono::high_resolution_clock::now();
    auto total_duration = chrono::duration_cast<chrono::milliseconds>(total_end - total_start);
    double total_time_ms = total_duration.count();
    string full_name;
    
    if (candidate)
    {
        if (candidatelistnottimed)
        {
            full_name = name + "_CandidateListNotTimed_";
        }
        else
        {
            full_name = name + "_CandidateListTimed_";
        }
    }
    else
    {
        string ls_type = steepest ? "Steepest" : "Greedy";
        string intra_type = use_swap ? "Swap" : "2-opt";
        string start_type = random_start ? "Random_INIT" : "Greedy_INIT";
        
        full_name = ls_type + "_" + intra_type + "_" + start_type;
    }

    print_stats("Local Search (" + full_name + ")", objectives, total_time_ms);
    export_tour_svg("best_ls_" + full_name + "_tour.svg", best_tour, nodes);
    export_tour_txt("best_ls_" + full_name + "_tour.txt", best_tour);
}


void run_ls_lm_experiment(string name, int n, int k, const vector<vector<int>> &d, const vector<Node> &nodes)
{
    const int N_RUNS = 200;
    vector<int> objectives;
    int best_obj = INT_MAX;
    vector<int> best_tour;

    mt19937 rand_start_rng{6767};
    
    name = name + "_Random_INIT";

    auto total_start = chrono::high_resolution_clock::now();

    for (int t = 0; t < N_RUNS; t++)
    {
        vector<int> start_tour = random_solution(n, k);
        vector<int> final_tour = local_search_steepest_LM(start_tour, d, nodes);

        int obj = tour_objective(final_tour, d, nodes);
        objectives.push_back(obj);

        if (obj < best_obj)
        {
            best_obj = obj;
            best_tour = final_tour;
        }
    }

    auto total_end = chrono::high_resolution_clock::now();
    auto total_duration = chrono::duration_cast<chrono::milliseconds>(total_end - total_start);
    double total_time_ms = total_duration.count();

    print_stats("Local Search (" + name + ")", objectives, total_time_ms);
    export_tour_svg("best_ls_" + name + "_tour.svg", best_tour, nodes);
    export_tour_txt("best_ls_" + name + "_tour.txt", best_tour);
}


// ------------------------------------ ASSIGNMENT 8: SIMILARITY ANALYSIS ------------------------------------ //

int count_common_nodes(const vector<int>& t1, const vector<int>& t2) {
    vector<int> s1 = t1;
    vector<int> s2 = t2;
    sort(s1.begin(), s1.end());
    sort(s2.begin(), s2.end());
    
    vector<int> intersection;
    set_intersection(s1.begin(), s1.end(), s2.begin(), s2.end(), back_inserter(intersection));
    return intersection.size();
}

int count_common_edges(const vector<int>& t1, const vector<int>& t2) {
    auto get_edges = [](const vector<int>& t) {
        set<pair<int, int>> edges;
        int sz = t.size();
        for (int i = 0; i < sz; ++i) {
            int u = t[i];
            int v = t[(i + 1) % sz];
            if (u > v) swap(u, v);
            edges.insert({u, v});
        }
        return edges;
    };

    set<pair<int, int>> edges1 = get_edges(t1);
    set<pair<int, int>> edges2 = get_edges(t2);

    int common = 0;
    for (auto& e : edges1) {
        if (edges2.count(e)) {
            common++;
        }
    }
    return common;
}

void run_similarity_experiment(const vector<vector<int>>& d, const vector<Node>& nodes, const string& instance_name) {
    cout << "\n=========================================================\n";
    cout << "  RUNNING SIMILARITY ANALYSIS\n";
    cout << "=========================================================\n";

    int n = d.size();
    int k = (n + 1) / 2;
    const int NUM_SOLUTIONS = 1000;

    // 1. Generate "Very Good Solution" using ILS
    cout << "Generating High-Quality Reference Solution with ILS...\n";
    ILSBatchResult ils_res = ils_run_batch(d, nodes, 2000, 20, 1);
    
    // We need the actual tour. Let's run ILS one more time specifically to capture the tour.
    vector<int> global_best_tour;
    {
        vector<int> current = random_solution(n, k);
        current = local_search_steepest(current, d, nodes, false);
        int current_obj = tour_objective(current, d, nodes);
        global_best_tour = current;
        int best_obj = current_obj;
        
        auto start = chrono::high_resolution_clock::now();
        while(true) {
             if (chrono::duration_cast<chrono::milliseconds>(chrono::high_resolution_clock::now() - start).count() > 2000) break;
             vector<int> p = perturb(global_best_tour, 20);
             vector<int> imp = local_search_steepest(p, d, nodes, false);
             int obj = tour_objective(imp, d, nodes);
             if(obj < best_obj) {
                 best_obj = obj;
                 global_best_tour = imp;
             }
        }
    }
    int global_best_obj = tour_objective(global_best_tour, d, nodes);
    cout << "    Reference Best Obj: " << global_best_obj << "\n";

    // 2. Generate 1000 Local Optima using Greedy LS
    cout << "Generating " << NUM_SOLUTIONS << " local optima with Greedy LS...\n";
    
    struct SolutionEntry {
        int id;
        vector<int> tour;
        int obj;
    };
    
    vector<SolutionEntry> population;
    population.reserve(NUM_SOLUTIONS);

    int local_min_obj = INT_MAX;
    int local_best_idx = -1;

    for (int i = 0; i < NUM_SOLUTIONS; ++i) {
        vector<int> start = random_solution(n, k);
        // Use Greedy Local Search as requested
        vector<int> optimized = local_search_greedy(start, d, nodes, false); // false = 2-opt
        int obj = tour_objective(optimized, d, nodes);

        population.push_back({i, optimized, obj});

        if (obj < local_min_obj) {
            local_min_obj = obj;
            local_best_idx = i;
        }
    }
    cout << "    Best of 1000 Greedy Optima: " << local_min_obj << "\n";

    // 3. Compute Similarities and Export
    string filename = instance_name + "_similarity_data.csv";
    ofstream out(filename);
    out << "obj,sim_nodes_global,sim_edges_global,sim_nodes_local,sim_edges_local,avg_sim_nodes,avg_sim_edges,is_local_best\n";
    
    for (int i = 0; i < NUM_SOLUTIONS; ++i) {
        const auto& sol = population[i];

        // A. Similarity to Very Good Solution (ILS)
        int sn_global = count_common_nodes(sol.tour, global_best_tour);
        int se_global = count_common_edges(sol.tour, global_best_tour);

        // B. Similarity to Best of Batch (Local Best)
        int sn_local = -1;
        int se_local = -1;
        if (i != local_best_idx) {
            sn_local = count_common_nodes(sol.tour, population[local_best_idx].tour);
            se_local = count_common_edges(sol.tour, population[local_best_idx].tour);
        }

        // C. Average Similarity to all other local optima
        long sum_nodes = 0;
        long sum_edges = 0;
        int count = 0;

        for (int j = 0; j < NUM_SOLUTIONS; ++j) {
            if (i == j) continue;
            sum_nodes += count_common_nodes(sol.tour, population[j].tour);
            sum_edges += count_common_edges(sol.tour, population[j].tour);
            count++;
        }

        double avg_sn = (double)sum_nodes / count;
        double avg_se = (double)sum_edges / count;

        out << sol.obj << "," 
            << sn_global << "," << se_global << ","
            << sn_local << "," << se_local << ","
            << avg_sn << "," << avg_se << ","
            << (i == local_best_idx ? 1 : 0) << "\n";
    }

    out.close();
    cout << "  > Data exported to " << filename << "\n";
}


// ------------------------------------ ASSIGNMENT 9: HYBRID EVOLUTIONARY ALGORITHM ------------------------------------ //

const int POPULATION_SIZE = 20;

// Struct to represent a solution in the population
struct Solution {
    vector<int> tour;
    int obj_value;

    // Default constructor for vector initialization
    Solution() : obj_value(INT_MAX) {}
    Solution(const vector<int>& t, int obj) : tour(t), obj_value(obj) {}
};

// Custom comparison for sorting the population (better solutions come first)
bool compareSolutions(const Solution& a, const Solution& b) {
    return a.obj_value < b.obj_value;
}

// Function to check if a tour is already in the population
bool is_tour_duplicate(int obj, const unordered_set<int>& population_scores, const vector<vector<int>>& d, const vector<Node>& nodes) {
    return population_scores.count(obj);  
}

// Function to select two parents using uniform probability
pair<int, int> select_parents_uniform(int pop_size, mt19937& rng) {
    uniform_int_distribution<int> dist(0, pop_size - 1);
    int p1 = dist(rng);
    int p2 = dist(rng);
    // Ensure parents are different
    while (p1 == p2) {
        p2 = dist(rng);
    }
    return {p1, p2};
}

// ======================= RECOMBINATION OPERATOR 1 =======================

vector<int> recombine_operator_1(const vector<int>& tour1, const vector<int>& tour2, int k, 
                                 const vector<vector<int>>& d, const vector<Node>& nodes, mt19937& rng) {
    int n = d.size();
    
    static vector<bool> in_p2;
    static vector<bool> visited;
    static vector<vector<int>> adj; 
    
    // Resize if necessary (only happens once or if N changes)
    if (in_p2.size() != n) { in_p2.assign(n, false); visited.assign(n, false); adj.assign(n, vector<int>()); }
    else { fill(in_p2.begin(), in_p2.end(), false); fill(visited.begin(), visited.end(), false); }

    // Clear adjacency list (don't reallocate internal vectors, just clear)
    for(auto& row : adj) row.clear();

    // 1. Map Tour 2 nodes
    for (int v : tour2) in_p2[v] = true;

    // 2. Identify Common Nodes
    vector<int> common_nodes;
    common_nodes.reserve(tour1.size());
    for (int v : tour1) {
        if (in_p2[v]) common_nodes.push_back(v);
    }

    // 3. Fast Edge Lookup Setup
    vector<long long> p2_edges_flat;
    p2_edges_flat.reserve(tour2.size());
    int m2 = tour2.size();
    for (int i = 0; i < m2; ++i) {
        int u = tour2[i];
        int v = tour2[(i + 1) % m2];
        if (u > v) swap(u, v);
        p2_edges_flat.push_back((long long)u * n + v);
    }

    sort(p2_edges_flat.begin(), p2_edges_flat.end());

    // 4. Build Common Subgraph Adjacency
    int m1 = tour1.size();
    for (int i = 0; i < m1; ++i) {
        int u = tour1[i];
        int v = tour1[(i + 1) % m1];
        
        int u_s = u, v_s = v;
        if (u_s > v_s) swap(u_s, v_s);
        long long hash = (long long)u_s * n + v_s;

        if (binary_search(p2_edges_flat.begin(), p2_edges_flat.end(), hash)) {
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
    }

    // 5. Construct Fragments
    vector<vector<int>> fragments;
    fragments.reserve(k);

    for (int node : common_nodes) {
        if (visited[node]) continue;

        // Check if isolated common node (no common edges)
        if (adj[node].empty()) {
            visited[node] = true;
            fragments.push_back({node});
            continue;
        }

        // It's part of a path. Find an endpoint to start traversal.
        // In a path of edges, endpoints have degree 1 (in the 'adj' subgraph).
        // If it's a full cycle (rare but possible), any node is fine.
        int start_node = node;
        
        // Simple heuristic: try to find a degree-1 node in the component to start traversal        
        deque<int> path_deq;
        path_deq.push_back(node);
        visited[node] = true;

        // Traverse "Forward"
        int curr = node;
        while(true) {
            int next = -1;
            for(int neighbor : adj[curr]) {
                if(!visited[neighbor]) { next = neighbor; break; }
            }
            if(next != -1) {
                path_deq.push_back(next);
                visited[next] = true;
                curr = next;
            } else break;
        }

        // Traverse "Backward" from original node
        curr = node;
        while(true) {
            int next = -1;
            for(int neighbor : adj[curr]) {
                if(!visited[neighbor]) { next = neighbor; break; }
            }
            if(next != -1) {
                path_deq.push_front(next);
                visited[next] = true;
                curr = next;
            } else break;
        }
        
        fragments.emplace_back(path_deq.begin(), path_deq.end());
    }

    // 6. Fill with Random Nodes
    int current_size = 0;
    for (const auto& frag : fragments) current_size += frag.size();

    if (current_size < k) {
        vector<int> available;
        available.reserve(n - current_size);
        for (int i = 0; i < n; ++i) {
            if (!visited[i]) available.push_back(i);
        }
        
        shuffle(available.begin(), available.end(), rng);

        int needed = k - current_size;
        for (int i = 0; i < needed; ++i) {
            fragments.push_back({available[i]});
        }
    }

    // 7. Connect Subpaths
    shuffle(fragments.begin(), fragments.end(), rng);
    
    vector<int> offspring;
    offspring.reserve(k);
    
    // 50% chance to flip fragments
    uniform_int_distribution<int> dist(0, 1);

    for (const auto& frag : fragments) {
        if (frag.size() > 1 && dist(rng)) {
            offspring.insert(offspring.end(), frag.rbegin(), frag.rend());
        } else {
            offspring.insert(offspring.end(), frag.begin(), frag.end());
        }
    }

    return offspring;
}

// ======================= RECOMBINATION OPERATOR 2 =======================

vector<int> recombine_operator_2(const vector<int>& tour1, const vector<int>& tour2, int k, const vector<vector<int>>& d, const vector<Node>& nodes, mt19937& rng) {
    // 1. Choose parent1 as starting solution
    vector<int> initial_tour = tour1;

    // 2. Identify nodes present in parent2
    unordered_set<int> nodes_in_p2(tour2.begin(), tour2.end());

    // 3. Remove all nodes from parent1 that are NOT present in parent2
    vector<int> broken_tour;
    broken_tour.reserve(initial_tour.size());
    for (int node : initial_tour) {
        if (nodes_in_p2.count(node)) {
            broken_tour.push_back(node);
        }
    }

    // 4. Repair using the LNS repair heuristic (Greedy Regret)
    // The repairLNS function is designed to take a broken tour and build it up to size k
    // using the greedy regret heuristic.
    vector<int> repaired_tour = repairLNS(broken_tour, d, nodes);

    return repaired_tour;
}

// ======================= HYBRID EVOLUTIONARY ALGORITHM =======================

vector<int> hybrid_evolutionary_algorithm(const vector<vector<int>>& d, const vector<Node>& nodes, double time_limit_ms, int operator_type, bool apply_ls_to_offspring) {    
    int n = d.size();
    int k = (n + 1) / 2;
    mt19937 rand_start_rng{6767};
    
    auto start_run = chrono::high_resolution_clock::now();

    vector<Solution> population(POPULATION_SIZE);
    unordered_set<int> population_scores(POPULATION_SIZE);
    vector<int> ils_results;
    int ls_runs = 0;
    
    int global_best_obj = INT_MAX;
    vector<int> global_best_tour;

    for (int i = 0; i < POPULATION_SIZE; ++i) {
        vector<int> start_tour = random_solution(n, k);
        // Apply local search to the initial population
        vector<int> final_tour = local_search_steepest(start_tour, d, nodes, false); 
        ls_runs++;
        int obj = tour_objective(final_tour, d, nodes);

        if (!is_tour_duplicate(obj, population_scores, d, nodes)) {
            population[i] = {final_tour, obj};
            population_scores.insert(obj);
        } else {
            // Re-run if a duplicate is found (simple re-try mechanism)
            i--;
        }
    }

    sort(population.begin(), population.end(), compareSolutions);
    
    // Set global best from initial population
    global_best_obj = population[0].obj_value;
    global_best_tour = population[0].tour;
    ils_results.push_back(global_best_obj); // Treat the initialization as the first 'best run'

    int generations = 0;

    while (true) {
        auto now = chrono::high_resolution_clock::now();
        double elapsed_ms = chrono::duration_cast<chrono::milliseconds>(now - start_run).count();

        if (elapsed_ms >= time_limit_ms)
            break;

        pair<int, int> parent_indices = select_parents_uniform(POPULATION_SIZE, rand_start_rng);
        const vector<int>& p1_tour = population[parent_indices.first].tour;
        const vector<int>& p2_tour = population[parent_indices.second].tour;

         // 2. Recombination to create offspring
        vector<int> offspring_tour;
        if (operator_type == 1) {
            offspring_tour = recombine_operator_1(p1_tour, p2_tour, k, d, nodes, rand_start_rng);
        } else { // operator_type == 2
            // Randomly pick which parent is P_start for the operator
            uniform_int_distribution<int> bool_dist(0, 1);
            if (bool_dist(rand_start_rng) == 0) {
                offspring_tour = recombine_operator_2(p1_tour, p2_tour, k, d, nodes, rand_start_rng);
            } else {
                offspring_tour = recombine_operator_2(p2_tour, p1_tour, k, d, nodes, rand_start_rng);
            }
        }
        
        // 3. Local Search (if enabled)
        if (apply_ls_to_offspring) {
            offspring_tour = local_search_steepest(offspring_tour, d, nodes, false);
            ls_runs++;
        }

        // 4. Evaluation
        int offspring_obj = tour_objective(offspring_tour, d, nodes);


        // 5. Check for insertion (Steady-State logic)
        // If offspring is better than the WORST solution in the population
        // AND not a duplicate
        if (offspring_obj < population.back().obj_value && !is_tour_duplicate(offspring_obj, population_scores, d, nodes)) {
            
            int worst_obj = population.back().obj_value;
            population_scores.erase(worst_obj);
            population.pop_back();

            // Insert new (Sorted Insert)
            // Use upper_bound to find the first element that is GREATER than offspring_obj
            // This maintains sorted order [Smallest .... Largest]
            auto it = upper_bound(population.begin(), population.end(), 
                                  Solution({}, offspring_obj), 
                                  [](const Solution& val, const Solution& s) {
                                      return val.obj_value < s.obj_value;
                                  });
            
            population.insert(it, {offspring_tour, offspring_obj});
            population_scores.insert(offspring_obj);
            // Update global best
            if (offspring_obj < global_best_obj) {
                global_best_obj = offspring_obj;
                global_best_tour = offspring_tour;
                // cout << "Generation " << generations << ": New Best Obj = " << global_best_obj << "\n";
            }
        }
        
        generations++;
    }
    
    // --- Collect Final Statistics ---
    auto global_end = chrono::high_resolution_clock::now();
    double total_time_ms = chrono::duration_cast<chrono::milliseconds>(global_end - start_run).count();
    cout << " Generations: " << generations << "\n";
    cout << " Local search runs: " << ls_runs << "\n";
    cout << " Obj: " << global_best_obj << "\n";


    return global_best_tour;
}

void run_hea_experiment(const vector<vector<int>> &d, const vector<Node> &nodes, double time_limit_ms, int operator_type, bool apply_ls_to_offspring) {
    string op_name = (operator_type == 1) ? "Operator1" : "Operator2";
    string ls_mode = apply_ls_to_offspring ? "LS_ON" : "LS_OFF";
    string exp_name = "H-EA_" + op_name + "_" + ls_mode;
    const int N_EXPERIMENTS = 20;

    int n = d.size();
    int k = (n + 1) / 2;

    vector<int> best_overall;
    int best_overall_obj = INT_MAX;

    vector<int> hea_results; 

    auto global_start = chrono::high_resolution_clock::now();

    // ------------------------- run LNS N times -----------------------
    for (int run = 0; run < N_EXPERIMENTS; run++)
    {
        cout << "=========================================================\n";
        cout << " HEA run: " << run << "\n";
        vector<int> best = hybrid_evolutionary_algorithm(d, nodes, time_limit_ms, operator_type, apply_ls_to_offspring);
        int best_obj = tour_objective(best, d, nodes);

        // record results
        hea_results.push_back(best_obj);

        if (best_obj < best_overall_obj)
        {
            best_overall_obj = best_obj;
            best_overall = best;
        }
    }

    // ------------------------- statistics ------------------------
    auto global_end = chrono::high_resolution_clock::now();
    double total_time_ms = chrono::duration_cast<chrono::milliseconds>(global_end - global_start).count();

    print_stats(exp_name, hea_results, total_time_ms);

    export_tour_svg("best_" + exp_name + "_tour.svg", best_overall, nodes);
    export_tour_txt("best_" + exp_name + "_tour.txt", best_overall);
}

// ------------------------------------ MAIN ------------------------------------ //

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        cerr << "Usage: " << argv[0] << " <instance-file>\n";
        return 1;
    }
    string fname = argv[1];
    vector<Node> nodes = read_instance(fname);
    int n = nodes.size();
    if (n == 0)
    {
        cerr << "No nodes read from file.\n";
        return 1;
    }

    int k = (n + 1) / 2; // half of the nodes, rounded up
    cout << "Read " << n << " nodes; selecting k = " << k << " nodes per solution.\n";

    auto d = compute_distance_matrix(nodes);

    cout << "\n=============== Running MSLS ===============\n";
    double avg_msls_time_ms = msls(d, nodes);

    cout << "\n===== Running ILS =====\n";
    ils(d, nodes, avg_msls_time_ms, 20);

    cout << "\n===== Running LNS =====\n";
    run_lns_experiment(d, nodes, avg_msls_time_ms, false);

    run_lns_experiment(d, nodes, avg_msls_time_ms, true);

    cout << "\n\n========== Running Hybrid Evolutionary Algorithm (Op 1, LS ON) ==========\n";
    run_hea_experiment(d, nodes, avg_msls_time_ms, 1, true);

    cout << "\n\n========== Running Hybrid Evolutionary Algorithm (Op 2, LS ON) ==========\n";
    run_hea_experiment(d, nodes, avg_msls_time_ms, 2, true);

    cout << "\n\n========== Running Hybrid Evolutionary Algorithm (Op 2, LS OFF) ==========\n";
    run_hea_experiment(d, nodes, avg_msls_time_ms, 2, false);

    return 0;
}