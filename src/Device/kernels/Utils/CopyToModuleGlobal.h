/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef KERNELS_COPY_TO_MODULE_GLOBAL_H
#define KERNELS_COPY_TO_MODULE_GLOBAL_H

#include "Device/includes/FixIntellisense.h"

/**
 * Copies 'byte_count' bytes from 'source' to 'destination': one 4-byte word per thread, and the thread after the last whole word copies the remaining
 * bytes.
 *
 * GPUKernel::upload_to_module_global() launches it to write the render data of a kernel into the module global of that kernel. On the stream of the
 * kernels, the copy runs on the compute queue, ordered between the previous kernel and the next one like any other kernel. A host to device copy would
 * run on the copy engine, and the HIP runtime orders such a copy by making the host wait for the previous kernel to finish before submitting the copy,
 * then for the copy to finish before submitting the next kernel: the GPU idles twice per upload.
 *
 * 'source' is the device address of pinned host memory: the threads read the host data over the bus.
 */
#ifdef __KERNELCC__
GLOBAL_KERNEL_SIGNATURE(void) CopyToModuleGlobal(const unsigned int* source, unsigned int* destination, unsigned int byte_count)
#else
GLOBAL_KERNEL_SIGNATURE(void) inline CopyToModuleGlobal(const unsigned int* source, unsigned int* destination, unsigned int byte_count)
#endif
{
	unsigned int word_index = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int word_count = byte_count / 4;
	if (word_index < word_count)
		destination[word_index] = source[word_index];
	else if (word_index == word_count)
	{
		// HIPRTC removes the unread trailing bytes of a raw byte global, so the size of a module global is not always a multiple of 4
		const unsigned char* source_bytes = reinterpret_cast<const unsigned char*>(source);

		unsigned char* destination_bytes = reinterpret_cast<unsigned char*>(destination);
		for (unsigned int byte_index = word_count * 4; byte_index < byte_count; byte_index++)
			destination_bytes[byte_index] = source_bytes[byte_index];
	}
}

#endif // #ifndef KERNELS_COPY_TO_MODULE_GLOBAL_H
