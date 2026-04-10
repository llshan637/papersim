/*
 * Copyright (c) 2022 by Zhijie Fan, All Rights Reserved.
 */
#pragma once
#include <ostream>
#include <time.h>

class Timer
{
    clock_t t;

public:
    Timer(void){};

    void start(void) { t = clock(); }
    void reset(void) { t = clock(); }

    void print(std::string msg, std::ostream &os)
    {
        clock_t t_now = clock();
        os << msg << " : " << (double)(t_now - t) / CLOCKS_PER_SEC << "s" << std::endl;
    }

    double time_elapse(void)
    {
        clock_t t_now = clock();
        return ((double)(t_now - t) / CLOCKS_PER_SEC);
    }
};

namespace timer
{
    class SimpleTimer
    {
        clock_t t;

    public:
        SimpleTimer(void){};

        void start(void) { t = clock(); }
        void reset(void) { t = clock(); }

        void print(std::string msg, std::ostream &os)
        {
            clock_t t_now = clock();
            os << msg << " : " << (double)(t_now - t) / CLOCKS_PER_SEC << "s" << std::endl;
        }

        double time_elapse(void)
        {
            clock_t t_now = clock();
            return ((double)(t_now - t) / CLOCKS_PER_SEC);
        }
    };
} // namespace timer
