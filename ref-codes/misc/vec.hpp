#pragma once

#include <iostream>
#include <array>
#include <cmath>

template <unsigned int N>
class Vec
{
public:
    Vec(void) { data.fill(0); };
    Vec(const std::array<double, N> &v) : data(v){};
    Vec(const Vec &v) : data(v.data){};
    ~Vec(void){};

    Vec &operator=(const Vec &v)
    {
        for (unsigned int k = 0; k < N; k++)
            data[k] = v.data[k];
        return *this;
    }

    Vec &operator+=(const Vec &v)
    {
        for (unsigned int k = 0; k < N; k++)
            data[k] += v.data[k];
        return *this;
    }
    Vec &operator-=(const Vec &v)
    {
        for (unsigned int k = 0; k < N; k++)
            data[k] -= v.data[k];
        return *this;
    }
    Vec &operator*=(double r)
    {
        for (unsigned int k = 0; k < N; k++)
            data[k] *= r;
        return *this;
    }
    Vec &operator/=(double r)
    {
        for (unsigned int k = 0; k < N; k++)
            data[k] /= r;
        return *this;
    }

    double &operator[](unsigned int n) { return data[n % N]; }
    const double &operator[](unsigned int n) const { return data[n % N]; }

    void zeros(void) { data.fill(0); }

    double norm(void)
    {
        double sum = 0;
        for (unsigned int k = 0; k < N; k++)
            sum += pow(this->data[k], 2);
        return sqrt(sum);
    }

    double norm2(void)
    {
        double sum = 0;
        for (unsigned int k = 0; k < N; k++)
            sum += pow(this->data[k], 2);
        return sum;
    }

    std::array<double, N> data;
};

template <unsigned int N>
Vec<N> operator*(double r, const Vec<N> &v)
{
    Vec<N> u;
    for (unsigned int k = 0; k < N; k++)
        u.data[k] = r * v.data[k];

    return u;
}

template <unsigned int N>
Vec<N> operator+(const Vec<N> &va, const Vec<N> &vb)
{
    Vec<N> u;
    for (unsigned int k = 0; k < N; k++)
        u.data[k] = va.data[k] + vb.data[k];

    return u;
}

template <unsigned int N>
Vec<N> operator-(const Vec<N> &va, const Vec<N> &vb)
{
    Vec<N> u;
    for (unsigned int k = 0; k < N; k++)
        u.data[k] = va.data[k] - vb.data[k];

    return u;
}

template <unsigned int N>
double dot(const Vec<N> &u, const Vec<N> &v)
{
    double sum = 0;
    for (unsigned int k = 0; k < N; k++)
        sum += u.data[k] * v.data[k];
    return sum;
}

template <unsigned int N>
std::ostream &operator<<(std::ostream &os, const Vec<N> &x)
{
    for (unsigned int k = 0; k < N; k++)
        os << x.data[k] << '\t';
    return os;
}