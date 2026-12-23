using Faiss.Cpu.Interfaces;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;

namespace Faiss.Cpu.Serializer;

public static class BinaryIndexSerializer
{
    public static void Write(ISerializableBinaryIndex index, string filePath)
    {
        FaissErrorHandler.ThrowIfError(
            Native.faiss_write_index_binary_fname(index.Handle, filePath)
        );
    }

    public static void Write(ISerializableBinaryIndex index, Stream stream) =>
        StreamIO.Write(stream, ioWriter => Native.faiss_write_index_binary_custom(index.Handle, ioWriter));
}
