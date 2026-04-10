#pragma once

#include <time.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
// A collection of Random number generators
// Version 1

namespace rng
{
    // Generate a uniform random number in range [0,1)
    inline double rand1(void) { return drand48(); }
    // Initialize random number seed using current time
    void init_srand(void);

    // A random number generator by Prof.YouJin Deng
    // This RNG has very long period, while other statistical properties are currently unknown.
    // The generator is seeded using one number of int type in range -2^32 ~ 2^32-1
    // This generator is a composed generator, the final output is xor operation of two lagged Fibonacci generator (LFG) using S_n = S_k^S_j
    // The lagged Fibonacci generators are initialized using a composed LCG and have distinct lengths and lags.
    // Note that the lagged Fibonacci generator using xor operation is a two-tap generalised feedback shift register.
    class RandomNumGen_Deng
    {
    private:
        double tm32;
        int mult;
        int mod2, mul2;
        int len1, ifd1;
        int len2, ifd2;
        int *inxt1, *inxt2, *ir1, *ir2;
        int ipnt1, ipnf1;
        int ipnt2, ipnf2;
        int mxrn;
        int *irn;

        int Seed;
        int nrannr;

    public:
        RandomNumGen_Deng(int Seed = 1);
        ~RandomNumGen_Deng(void);

        void Init(int Seed);

        int getRandomNum();

        int getRandomNum(int MaxNum);
        long getRandomNum(long MaxNum);

        double doub();
        double getRandomDouble(double a, double b);
    };

    inline int RandomNumGen_Deng::getRandomNum()
    {
        int i_r, l_r, k_r;
        nrannr = nrannr + 1;
        if (nrannr >= mxrn)
        {
            nrannr = 1;
            for (i_r = 1; i_r <= mxrn; i_r++)
            {
                l_r = ir1[ipnt1] ^ ir1[ipnf1];
                k_r = ir2[ipnt2] ^ ir2[ipnf2];

                irn[i_r] = k_r ^ l_r;

                ir1[ipnt1] = l_r;
                ipnt1 = inxt1[ipnt1];
                ipnf1 = inxt1[ipnf1];

                ir2[ipnt2] = k_r;
                ipnt2 = inxt2[ipnt2];
                ipnf2 = inxt2[ipnf2];
            }
        }
        return irn[nrannr];
    }

    inline int RandomNumGen_Deng::getRandomNum(int MaxNum)
    {
        return (int)(MaxNum * doub());
    }

    inline long RandomNumGen_Deng::getRandomNum(long MaxNum)
    {
        return (long)(MaxNum * doub());
    }

    inline double RandomNumGen_Deng::doub()
    {
        return getRandomNum() * tm32 + 0.5e0;
    }

    inline double RandomNumGen_Deng::getRandomDouble(double a, double b)
    {
        return doub() * (b - a) + a;
    }

    // The random number generator from the book Numerical Recipes
    // This is a combined generator with a period of ~ 3.138*10^57
    // Ran = (A1_l(C3)+A3_r)^B1
    // Here A1_l and A3_r are two xorshift generator, and C1 is a LCG, B1 is a MWC
    // The output of C1 is used as the input state of A1_l, which is a successor relation
    class Ran_Numerical_Recipes
    {
    private:
        uint64_t u, v, w, x;

    public:
        Ran_Numerical_Recipes(uint64_t seed);

        // Return random unsigned 64bit int using (A1_l(C3)+A3_r)^B1
        uint64_t int64();

        // Return 32-bit random integer.
        uint32_t int32();

        // Return random double-precision floating value in the range 0. to 1.
        double doub();
    };

    inline uint64_t Ran_Numerical_Recipes::int64()
    {
        u = u * 2862933555777941757LL + 7046029254386353087LL;

        v ^= v >> 17;
        v ^= v << 31;
        v ^= v >> 8;

        w = 4294957665U * (w & 0xffffffff) + (w >> 32);

        x = u ^ (u << 21);
        x ^= x >> 35;
        x ^= x << 4;

        return (x + v) ^ w;
    }

    inline uint32_t Ran_Numerical_Recipes::int32()
    {
        return (uint32_t)int64();
    }

    inline double Ran_Numerical_Recipes::doub()
    {
        return 5.42101086242752217E-20 * int64();
    }

    // SplitMix64 RNG
    // Can be used to calculate initial states for more complex PRNG
    class SplitMix64
    {
    private:
        uint64_t state_;

    public:
        SplitMix64(uint64_t seed);

        void Init(uint64_t seed);

        uint64_t int64();
    };

    inline void SplitMix64::Init(uint64_t seed)
    {
        state_ = seed;
    }

    inline uint64_t SplitMix64::int64()
    {
        uint64_t result = (state_ += 0x9E3779B97f4A7C15);
        result = (result ^ (result >> 30)) * 0xBF58476D1CE4E5B9;
        result = (result ^ (result >> 27)) * 0x94D049BB133111EB;
        return result ^ (result >> 31);
    }

    // Xoshiro256** generator
    // The four internal state are initialized using a SplitMix64 generator
    class RNG_XoShiRo256ss
    {
    private:
        uint64_t state_[4];

        // 64 bit rotation operation
        uint64_t rol64(uint64_t x, int k);

    public:
        RNG_XoShiRo256ss(uint64_t seed);

        void Init(uint64_t seed);

        uint64_t int64();
    };

    inline uint64_t RNG_XoShiRo256ss::rol64(uint64_t x, int k)
    {
        return (x << k) | (x >> (64 - k));
    }

    inline void RNG_XoShiRo256ss::Init(uint64_t seed)
    {
        SplitMix64 splitmix(seed);

        state_[0] = splitmix.int64();
        state_[1] = splitmix.int64();
        state_[2] = splitmix.int64();
        state_[3] = splitmix.int64();
    }

    inline uint64_t RNG_XoShiRo256ss::int64()
    {
        uint64_t const result = rol64(state_[1] * 5, 7) * 9;
        uint64_t const t = state_[1] << 17;

        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];

        state_[2] ^= t;
        state_[3] = rol64(state_[3], 45);

        return result;
    }
}
//===========================================================
