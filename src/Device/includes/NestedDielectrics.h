/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef DEVICE_NESTED_DIELECTRICS_H
#define DEVICE_NESTED_DIELECTRICS_H

#include "Device/includes/FixIntellisense.h"
#include "HostDeviceCommon/KernelOptions/KernelOptions.h"

#include <hiprt/hiprt_common.h>

#ifndef __KERNELCC__
#include <array>
#endif

/**
 * Reference:
 *
 * [1] [Simple Nested Dielectrics in Ray Traced Images, Schmidt, 2002]
 */
struct StackPriorityEntry
{
	// How many bits for encoding the packed priority
	// and its shift to locate the bits in the packed 32bits integer
	static constexpr unsigned int PRIORITY_BIT_MASK	 = 0b1111;
	static constexpr unsigned int PRIORITY_BIT_SHIFT = 0;
	static constexpr unsigned int PRIORITY_MAXIMUM	 = PRIORITY_BIT_MASK;
	// How many bits for encoding the topmost flag
	// and its shift to locate the bits in the packed 32bits integer
	static constexpr unsigned int TOPMOST_BIT_MASK	= 0b1;
	static constexpr unsigned int TOPMOST_BIT_SHIFT = PRIORITY_BIT_SHIFT + 4;
	// How many bits for encoding the odd_parity flag
	// and its shift to locate the bits in the packed 32bits integer
	static constexpr unsigned int ODD_PARTIY_BIT_MASK  = 0b1;
	static constexpr unsigned int ODD_PARTIY_BIT_SHIFT = TOPMOST_BIT_SHIFT + 1;

	// How many bits for encoding the material_index flag
	// and its shift to locate the bits in the packed 32bits integer
	// This is the rest of the bits after we've added the other flags
	static constexpr unsigned int COMBINED_OTHER_FLAGS =
		(PRIORITY_BIT_MASK << PRIORITY_BIT_SHIFT) | (TOPMOST_BIT_MASK << TOPMOST_BIT_SHIFT) | (ODD_PARTIY_BIT_MASK << ODD_PARTIY_BIT_SHIFT);
	static constexpr unsigned int MATERIAL_INDEX_BIT_SHIFT = ODD_PARTIY_BIT_SHIFT + 1;
	static constexpr unsigned int MATERIAL_INDEX_BIT_MASK  = (0xffffffff & (~COMBINED_OTHER_FLAGS)) >> MATERIAL_INDEX_BIT_SHIFT;
	// This 'MATERIAL_INDEX_MAXIMUM' is just an alias basically
	static constexpr unsigned int MATERIAL_INDEX_MAXIMUM = MATERIAL_INDEX_BIT_MASK;

	HIPRT_HOST_DEVICE void set_priority(int priority)
	{
		// Clear
		packed_data &= ~(PRIORITY_BIT_MASK << PRIORITY_BIT_SHIFT);
		// Set
		packed_data |= (priority & PRIORITY_BIT_MASK) << PRIORITY_BIT_SHIFT;
	}

	HIPRT_HOST_DEVICE void set_topmost(bool topmost)
	{
		// Clear
		packed_data &= ~(TOPMOST_BIT_MASK << TOPMOST_BIT_SHIFT);
		// Set
		packed_data |= (topmost == true) << TOPMOST_BIT_SHIFT;
	}

	HIPRT_HOST_DEVICE void set_odd_parity(bool odd_parity)
	{
		// Clear
		packed_data &= ~(ODD_PARTIY_BIT_MASK << ODD_PARTIY_BIT_SHIFT);
		// Set
		packed_data |= (odd_parity == true) << ODD_PARTIY_BIT_SHIFT;
	}

	HIPRT_HOST_DEVICE void set_material_index(int material_index)
	{
		// Clear
		packed_data &= ~(MATERIAL_INDEX_BIT_MASK << MATERIAL_INDEX_BIT_SHIFT);
		// Set
		packed_data |= (material_index & MATERIAL_INDEX_BIT_MASK) << MATERIAL_INDEX_BIT_SHIFT;
	}

	HIPRT_HOST_DEVICE int get_priority() const
	{
		return (packed_data >> PRIORITY_BIT_SHIFT) & PRIORITY_BIT_MASK;
	}
	HIPRT_HOST_DEVICE bool get_topmost() const
	{
		return (packed_data >> TOPMOST_BIT_SHIFT) & TOPMOST_BIT_MASK;
	}
	HIPRT_HOST_DEVICE bool get_odd_parity() const
	{
		return (packed_data >> ODD_PARTIY_BIT_SHIFT) & ODD_PARTIY_BIT_MASK;
	}
	HIPRT_HOST_DEVICE int get_material_index() const
	{
		return (packed_data >> MATERIAL_INDEX_BIT_SHIFT) & MATERIAL_INDEX_BIT_MASK;
	}

	// Packed data contains:
	//	- the priority of the stack entry
	//	- whether or not this is the topmost entry for that material in the stack
	//	- An odd_parity flag
	//	- The material index
	//
	// We get the bits:
	//
	// **** *** material index* **** **OT PRIO
	//
	// With :
	// - O the odd_parity flag
	// - T the topmost flag
	// - PRIO the dielectric priority
	unsigned int packed_data;
};

struct NestedDielectricsInteriorStack
{
	/**
	 * Pushes a new material index onto the stack
	 *
	 * Returns true if that intersection should be skipped (because we are currently in a material with
	 * higher priority than the material we just intersected)
	 *
	 * Returns false if that intersection should not be skipped
	 */
	HIPRT_HOST_DEVICE bool push(
		int material_index, int material_priority, int& out_incident_material_index, int& out_outgoing_material_index, bool& out_inside_material)
	{
		if (stack_position == NestedDielectricsStackSize - 1)
			// The stack is already at the maximum
			return false;

		// Material index and priority of the material we last entered before intersecting the
		// material we're currently inserting in the stack.
		// Entry 0 (air) is the fallback if no entry of the stack qualifies
		int last_entered_mat_index	  = stack_entries[0].get_material_index();
		int last_entered_mat_priority = stack_entries[0].get_priority();
		bool last_entered_mat_found	  = false;

		// Every loop over the stack visits all the entries, from the top, and skips the ones above the stack position: fully
		// unrolled, every entry index is then a compile-time constant. A single entry accessed with a runtime index would keep
		// the whole structure that holds the stack (the ray payload, its material included) in scratch memory
		UNROLL_LOOP
		for (int stack_index = NestedDielectricsStackSize - 1; stack_index >= 0; stack_index--)
		{
			StackPriorityEntry entry = stack_entries[stack_index];

			// The three conditions in order are:
			// 	- We found a materal in the stack that is not the material that we're currently intersecting
			//	- The entry of that material in the stack is the topmost (the last entry of its material kind)
			//	- The entry of that material in the stack is odd_parity = we've entered that material but haven't left it yet
			//
			//	= the last entered material
			if (!last_entered_mat_found && stack_index <= stack_position && entry.get_material_index() != material_index && entry.get_topmost() &&
				entry.get_odd_parity())
			{
				last_entered_mat_index	  = entry.get_material_index();
				last_entered_mat_priority = entry.get_priority();
				last_entered_mat_found	  = true;
			}
		}

		// Parity of the material we're inserting in the stack
		bool odd_parity = true;

		// Whether the stack holds a previous entry of the same material
		// as the one we're trying to insert in the stack.
		bool previous_same_mat_found = false;

		UNROLL_LOOP
		for (int stack_index = NestedDielectricsStackSize - 1; stack_index >= 0; stack_index--)
		{
			if (!previous_same_mat_found && stack_index <= stack_position && stack_entries[stack_index].get_material_index() == material_index)
			{
				// The previous stack entry of the same material is not the topmost anymore
				stack_entries[stack_index].set_topmost(false);
				// The current parity is the inverse of the previous one
				odd_parity = !stack_entries[stack_index].get_odd_parity();

				previous_same_mat_found = true;
			}
		}

		out_inside_material = !odd_parity;

		// Inserting the material in the stack
		if (stack_position < NestedDielectricsStackSize - 1)
			stack_position++;

		// The four fields cover all the bits of the entry
		StackPriorityEntry new_entry;
		new_entry.packed_data = 0;
		new_entry.set_material_index(material_index);
		new_entry.set_odd_parity(odd_parity);
		new_entry.set_topmost(true);
		new_entry.set_priority(material_priority);
		set_entry(stack_position, new_entry);

		if (material_priority < last_entered_mat_priority)
		{
			// Skipping the boundary because the intersected material has a
			// lower priority than the material we're currently in
			return true;
		}
		else
		{
			if (odd_parity)
			{
				// We are entering the material
				out_incident_material_index = last_entered_mat_index;
				out_outgoing_material_index = material_index;
			}
			else
			{
				// Exiting material
				out_incident_material_index = material_index;
				out_outgoing_material_index = last_entered_mat_index;
			}

			// Not skipping the boundary
			return false;
		}
	}

	HIPRT_HOST_DEVICE void pop(const bool inside_material)
	{
		int stack_top_mat_index = get_entry(stack_position).get_material_index();

		if (stack_position > 0)
			// Checking that we have room to pop.
			// For a very small stack (size of 2) that overflown
			// (we couldn't push all the material we needed to because of
			// stack size constraint), it can happen that the stack position
			// at this point is already 0 and we cannot pop.
			stack_position--;

		if (inside_material)
		{
			// Unrolled loops over the whole stack: see push()
			int previous_same_mat_index = -1;

			UNROLL_LOOP
			for (int stack_index = NestedDielectricsStackSize - 1; stack_index >= 0; stack_index--)
				if (previous_same_mat_index == -1 && stack_index <= stack_position && stack_entries[stack_index].get_material_index() == stack_top_mat_index)
					previous_same_mat_index = stack_index;

			if (previous_same_mat_index >= 0)
			{
				UNROLL_LOOP
				for (int i = 1; i < NestedDielectricsStackSize; i++)
					if (i > previous_same_mat_index && i <= stack_position)
						stack_entries[i - 1] = stack_entries[i];
			}

			// For very small stacks (2 for example), we may not be able to pop twice
			// at all so we check the position on the stack first
			if (stack_position > 0)
				stack_position--;
		}

		bool topmost_entry_found = false;

		UNROLL_LOOP
		for (int i = NestedDielectricsStackSize - 1; i >= 0; i--)
		{
			if (!topmost_entry_found && i <= stack_position && stack_entries[i].get_material_index() == stack_top_mat_index)
			{
				stack_entries[i].set_topmost(true);

				topmost_entry_found = true;
			}
		}
	}

	/**
	 * Entry at 'stack_index' of the stack, read with compile-time constant indices only, see push()
	 */
	HIPRT_HOST_DEVICE StackPriorityEntry get_entry(int stack_index) const
	{
		StackPriorityEntry entry;
		entry.packed_data = 0;

		// A mask per entry and not a selection between the entries: the compiler turns a selection between loads of the
		// entries into a single load at a runtime offset, which keeps the stack in scratch memory
		UNROLL_LOOP
		for (int entry_index = 0; entry_index < NestedDielectricsStackSize; entry_index++)
		{
			unsigned int entry_mask = entry_index == stack_index ? 0xFFFFFFFFu : 0u;

			entry.packed_data |= stack_entries[entry_index].packed_data & entry_mask;
		}

		return entry;
	}

	/**
	 * Writes 'entry' at 'stack_index' of the stack with compile-time constant indices only, see push()
	 */
	HIPRT_HOST_DEVICE void set_entry(int stack_index, StackPriorityEntry entry)
	{
		UNROLL_LOOP
		for (int entry_index = 0; entry_index < NestedDielectricsStackSize; entry_index++)
			if (entry_index == stack_index)
				stack_entries[entry_index] = entry;
	}

	// We only need all of this if the stack size is actually > 0,
	// otherwise, we're just not going to do the nested dielectrics handling at all

#ifdef __KERNELCC__
	StackPriorityEntry stack_entries[NestedDielectricsStackSize];
#else
	std::array<StackPriorityEntry, NestedDielectricsStackSize> stack_entries;
#endif

	static constexpr unsigned int MAX_MATERIAL_INDEX = StackPriorityEntry::MATERIAL_INDEX_MAXIMUM;

	// Stack position is pointing at the last valid entry.
	// Entry 0 is always present and represent air basically
	int stack_position = 0;
};

#endif // #ifndef DEVICE_NESTED_DIELECTRICS_H
