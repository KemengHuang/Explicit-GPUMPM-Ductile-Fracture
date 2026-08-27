#pragma once
class SPGridMask {
public:
	// The mask layout is hard-coded: 4^3 = 64 cells per page (6 bits) and
	// 2 bits per axis for the cell coordinate inside a page. The morton
	// layout of the whole program relies on this convention.
	SPGridMask() {
		struct_size = 6;
		element_size = 2;
	}
	~SPGridMask() {};
	static unsigned long long Linear_Offset(unsigned long long* mask, const int i, const int j, const int k);
	void getMasks(unsigned long long* mk_x, unsigned long long* mk_y, unsigned long long* mk_z);
	void getMasks(unsigned long long *mk_a);
	void Cal_Masks();
private:
	void Cal_elemMask();
	void Cal_pageMask();
	unsigned long long struct_size;
	unsigned long long element_size;
	unsigned long long elementMask_x;
	unsigned long long elementMask_y;
	unsigned long long elementMask_z;
	unsigned long long pageMask_x;
	unsigned long long pageMask_y;
	unsigned long long pageMask_z;
	unsigned long long mask_x;
	unsigned long long mask_y;
	unsigned long long mask_z;

};

