using System;
using Faiss.VectorData;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;

namespace Microsoft.Extensions.DependencyInjection;

public static class FaissServiceCollectionExtensions
{
    /// <param name="options">If they do not contain an embedding generator, the registered <see cref="IEmbeddingGenerator"/> is used.</param>
    /// <remarks>The store keeps its data in memory. With a lifetime other than <see cref="ServiceLifetime.Singleton"/> every instance starts empty.</remarks>
    public static IServiceCollection AddFaissVectorStore(this IServiceCollection services, FaissVectorStoreOptions? options = null, object? serviceId = null, ServiceLifetime lifetime = ServiceLifetime.Singleton)
    {
        ArgumentNullException.ThrowIfNull(services);

        services.Add(new ServiceDescriptor(typeof(FaissVectorStore), serviceId, (provider, _) =>
        {
            var configured = options ?? provider.GetService<FaissVectorStoreOptions>();

            return new FaissVectorStore(new FaissVectorStoreOptions
            {
                EmbeddingGenerator = configured?.EmbeddingGenerator ?? provider.GetService<IEmbeddingGenerator>(),
            });
        }, lifetime));

        services.Add(new ServiceDescriptor(typeof(VectorStore), serviceId, (provider, _) => provider.GetRequiredKeyedService<FaissVectorStore>(serviceId), lifetime));

        return services;
    }

    /// <remarks>Requires a store registered with <see cref="AddFaissVectorStore"/> under the same <paramref name="serviceId"/>.</remarks>
    public static IServiceCollection AddFaissCollection<TKey, TRecord>(this IServiceCollection services, string name, FaissCollectionOptions? options = null, object? serviceId = null, ServiceLifetime lifetime = ServiceLifetime.Singleton)
        where TKey : notnull
        where TRecord : class
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);

        services.Add(new ServiceDescriptor(typeof(FaissCollection<TKey, TRecord>), serviceId, (provider, _) =>
        {
            var store = provider.GetRequiredKeyedService<FaissVectorStore>(serviceId);
            FaissCollectionOptions resolved = options?.Clone() ?? new FaissCollectionOptions();
            resolved.EmbeddingGenerator ??= store.DefaultEmbeddingGenerator ?? provider.GetService<IEmbeddingGenerator>();

            return new FaissCollection<TKey, TRecord>(store, name, resolved);
        }, lifetime));

        services.Add(new ServiceDescriptor(typeof(VectorStoreCollection<TKey, TRecord>), serviceId, (provider, _) => provider.GetRequiredKeyedService<FaissCollection<TKey, TRecord>>(serviceId), lifetime));
        services.Add(new ServiceDescriptor(typeof(IVectorSearchable<TRecord>), serviceId, (provider, _) => provider.GetRequiredKeyedService<FaissCollection<TKey, TRecord>>(serviceId), lifetime));

        return services;
    }
}
