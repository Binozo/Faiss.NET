using System.Buffers;
using Faiss.Cpu.Transforms;

namespace Faiss.Cpu.Extensions;

/// <summary>
/// Provides extension methods for training FAISS vector transformations.
/// </summary>
public static class VectorTransformExtensions
{
    /// <summary>
    /// Trains the vector transform using a list of individual vectors.
    /// </summary>
    /// <remarks>
    /// This method efficiently flattens the provided list of vectors into a single, contiguous buffer 
    /// using <see cref="ArrayPool{T}.Shared"/> to minimize allocations during the training process.
    /// </remarks>
    /// <param name="vectorTransform">The vector transform instance to train.</param>
    /// <param name="vectors">A list of individual vectors, where each vector is represented as a memory block of floats.</param>
    /// <exception cref="ArgumentException">Thrown when the length of any vector in the list does not match the expected input dimension (<see cref="VectorTransform.DIn"/>) of the transform.</exception>
    public static void Train(this VectorTransform vectorTransform, IList<ReadOnlyMemory<float>> vectors)
    {
        if (vectors.Count == 0) return;

        int dimension = vectorTransform.DIn;
        int totalFloats = vectors.Count * dimension;
        
        float[] buffer = ArrayPool<float>.Shared.Rent(totalFloats);

        try
        {
            Span<float> destination = buffer.AsSpan(0, totalFloats);

            for (int i = 0; i < vectors.Count; i++)
            {
                ReadOnlySpan<float> source = vectors[i].Span;

                if (source.Length != dimension)
                {
                    throw new ArgumentException(
                        $"Vector at index {i} has dimension {source.Length}, expected {dimension}.");
                }

                source.CopyTo(destination.Slice(i * dimension, dimension));
            }

            vectorTransform.Train(vectors.Count, destination);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }
    }
}