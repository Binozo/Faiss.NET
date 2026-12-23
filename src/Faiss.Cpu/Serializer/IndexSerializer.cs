using Faiss.Cpu.Interfaces;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;

namespace Faiss.Cpu.Serializer;

/// <summary>
/// Faiss index serializer.
/// </summary>
public static class IndexSerializer
{
    public static void Write(ISerializableFloatIndex floatIndex, string filePath)
    {
        FaissErrorHandler.ThrowIfError(
            Native.faiss_write_index_fname(floatIndex.Handle, filePath)
        );
    }

    public static void Write(ISerializableFloatIndex index, Stream stream) =>
        StreamIO.Write(stream, ioWriter => Native.faiss_write_index_custom(index.Handle, ioWriter, 0));
}
