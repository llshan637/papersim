/*
 * Copyright (c) 2022 by Zhijie Fan, All Rights Reserved.
 */
#pragma once
#include <iostream>

inline int mod(int x, int m)
{
	if (x >= 0 && x < m)
		return x;
	else if (x < 0)
		return m - 1 - mod(-1 - x, m);
	else
		return x % m;
}