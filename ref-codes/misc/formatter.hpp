#pragma once

#include <vector>
#include <iostream>
#include <string>
#include <sstream>
#include <iomanip>

template <typename T>
std::string to_string_with_precision(const T a_value, const int n = 15)
{
    std::ostringstream out;
    out.precision(n);
    out << std::fixed << a_value;
    return out.str();
}

class OutputTable
{
public:
    OutputTable(int min_width = 8)
        : min_width_(min_width)
    {
    }

    template <typename T>
    void Add(const std::string &name, const T &value, const int precision = 16)
    {
        AddOutput(name, to_string_with_precision(value, precision));
    }

    void AddOutput(const std::string &name, const std::string &content)
    {
        content_str_.push_back(content);
        name_str_.push_back(name);
        int size = content_str_.size();
        int len = std::max(content.size(), name.size());
        len = std::max(len, size);
        col_width_.push_back(len);
    }

    void Print(std::ostream &os, bool print_header = true)
    {
        if (print_header)
        {
            os << "#    ";
            for (unsigned int i = 0; i < name_str_.size(); ++i)
            {
                os << std::left << std::setw(col_width_[i]) << i + 1 << "\t";
            }
            os << '\n';
            os << "#    ";
            for (unsigned int i = 0; i < name_str_.size(); ++i)
            {
                os << std::left << std::setw(col_width_[i]) << name_str_[i] << "\t";
            }
            os << '\n';
            os << "     ";
        }

        for (unsigned int i = 0; i < name_str_.size(); ++i)
        {
            os << std::setw(col_width_[i]) << content_str_[i] << "\t";
        }
        os << '\n';
    }

    void Clear()
    {
        content_str_.clear();
        name_str_.clear();
        col_width_.clear();
    }

private:
    std::vector<std::string> content_str_;
    std::vector<std::string> name_str_;
    std::vector<int> col_width_;
    int min_width_;
};
