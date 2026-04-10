#include "rng.hpp"

namespace rng
{
    void init_srand(void)
    {
        time_t seconds;
        time(&seconds);
        srand48(seconds);
    }

    RandomNumGen_Deng::RandomNumGen_Deng(int Seed)
    {
        Init(Seed);
    }

    RandomNumGen_Deng::~RandomNumGen_Deng()
    {
        delete[] inxt1;
        delete[] inxt2;

        delete[] ir1;
        delete[] ir2;

        delete[] irn;
    }

    void RandomNumGen_Deng::Init(int Seed)
    {
        tm32 = 1.0e0 / pow(2.0e0, 32.0e0);

        mult = 32781;

        mod2 = 2796203;
        mul2 = 125;

        len1 = 9689;
        ifd1 = 471;

        len2 = 127;
        ifd2 = 30;

        mxrn = 10000;

        inxt1 = new int[len1 + 1];
        ir1 = new int[len1 + 1];

        inxt2 = new int[len2 + 1];
        ir2 = new int[len2 + 1];

        irn = new int[mxrn + 1];

        int i_r, k_r, k1_r;
        int iseed;
        nrannr = mxrn;
        iseed = abs(Seed) + 1;

        k_r = pow(3.0, 18.0) + 2 * iseed;

        k1_r = 1313131 * iseed;
        k1_r = k1_r - (k1_r / mod2) * mod2;

        for (i_r = 1; i_r <= len1; i_r++)
        {
            k_r = k_r * mult;
            k1_r = k1_r * mul2;
            k1_r = k1_r - (k1_r / mod2) * mod2;
            ir1[i_r] = k_r + k1_r * 8193;
        }

        for (i_r = 1; i_r <= len2; i_r++)
        {
            k_r = k_r * mult;
            k1_r = k1_r * mul2;
            k1_r = k1_r - (k1_r / mod2) * mod2;
            ir2[i_r] = k_r + k1_r * 4099;
        }

        for (i_r = 1; i_r <= len1; i_r++)
        {
            inxt1[i_r] = i_r + 1;
        }
        inxt1[len1] = 1;
        ipnt1 = 1;
        ipnf1 = ifd1 + 1;

        for (i_r = 1; i_r <= len2; i_r++)
        {
            inxt2[i_r] = i_r + 1;
        }
        inxt2[len2] = 1;
        ipnt2 = 1;
        ipnf2 = ifd2 + 1;
    }

    Ran_Numerical_Recipes::Ran_Numerical_Recipes(uint64_t seed)
        : v(4101842887655102017LL), w(1)
    {
        u = seed ^ v;
        int64();
        v = u;
        int64();
        w = v;
        int64();
    }

    SplitMix64::SplitMix64(uint64_t seed)
    {
        Init(seed);
    }

    RNG_XoShiRo256ss::RNG_XoShiRo256ss(uint64_t seed)
    {
        Init(seed);
    }

}