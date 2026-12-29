using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using VectorData.ConformanceTests;

namespace Faiss.VectorData.Tests.Conformance;

public class FaissDependencyInjectionTests : DependencyInjectionTests<FaissVectorStore, FaissCollection<string, DependencyInjectionTests<string>.Record>, string, DependencyInjectionTests<string>.Record>
{
    protected override void PopulateConfiguration(ConfigurationManager configuration, object? serviceKey = null)
    {
        // Nothing to do
    }

    public override IEnumerable<Func<IServiceCollection, object?, ServiceLifetime, IServiceCollection>> StoreDelegates
    {
        get
        {
            yield return (services, serviceKey, lifetime) => services.AddFaissVectorStore(serviceId: serviceKey, lifetime: lifetime);
        }
    }

    public override IEnumerable<Func<IServiceCollection, object?, string, ServiceLifetime, IServiceCollection>> CollectionDelegates
    {
        get
        {
            yield return (services, serviceKey, name, lifetime) => services
                .AddFaissCollection<string, Record>(name, serviceId: serviceKey, lifetime: lifetime)
                .AddFaissVectorStore(serviceId: serviceKey, lifetime: lifetime);
        }
    }
}
