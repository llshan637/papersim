#pragma once

#include <vector>
#include <algorithm>

class UnionFind
{
public:
    UnionFind() {}

    UnionFind(int size)
    {
        Init(size);
    }

    void Init(int size)
    {
        label_.resize(size);
        Reset();
    }

    // Given a node x, this operation returns the identifier of the group that contains x.
    // If x and y are in the same group, Find(x) and Find(y) will return the same value.
    int Find(int x)
    {
        if (label_[x] < 0)
            return x; // x is the root of the tree
        else
            return label_[x] = Find(label_[x]); // path compression heuristic
    }

    // Given two nodes x and y, this operation merges the groups that contain them into a single group.
    void Union(int x, int y)
    {
        int rootX = Find(x);
        int rootY = Find(y);
        if (rootX != rootY)
        {
            // attach the smaller tree to the root of the larger one
            if (label_[rootX] > label_[rootY])
            {
                label_[rootY] += label_[rootX]; // update the rank
                label_[rootX] = rootY;          // connect to the new root
            }
            else
            {
                label_[rootX] += label_[rootY]; // update the rank
                label_[rootY] = rootX;          // connect to the new root
            }
        }
    }

    int GetLabel(int x) const { return label_[x]; }
    void Reset() { std::fill(label_.begin(), label_.end(), -1); }
    size_t Size() const { return label_.size(); }

private:
    // If a node x is the root of its group, then label_[x] is negative and its absolute value represents 
    // the size of the group. If x is not a root, then label_[x] stores the index of its parent node.
    std::vector<int> label_;
};
